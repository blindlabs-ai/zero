/-
  ZeroTcbSpec.lean -- Init-only Lean 4.36.0 mechanized soundness specification
  and end-to-end meta-theorem for the `zero-tcb` verifier (`check_safety`,
  `check_rewrites`, and `check_reg_map` / `check_lowering`).

  Constraints:
  - Zero external packages (Lean 4 Init only).
  - Pure constructive/standard proofs only: zero proof placeholders, zero custom
    postulates, and zero kernel-reduction shortcuts.
  - Pure 7-bit ASCII, standard compiler and formal-verification terminology.
-/

namespace ZeroTcbSpec

-- ============================================================================
-- 1. Modular Integer Wraparound (`WrapInterval`, `wrapBucket`, `wrap_domain_sound`)
-- ============================================================================

/-- Abstract integer interval annotated with bitwidth and signedness,
    mirroring `zero_ir::ValueDomain` paired with `ElemTy`. -/
structure WrapInterval where
  lo : Int
  hi : Int
  tyBits : Nat
  signed : Bool
  deriving DecidableEq, Repr

/-- Modular period `2^w` as an integer. -/
def wrapPeriod (w : Nat) : Int :=
  Int.ofNat (2 ^ w)

/-- Minimum representable value for a `w`-bit integer type (`0` when unsigned,
    `-2^(w-1)` when signed). -/
def natBase (w : Nat) (signed : Bool) : Int :=
  if signed then -(Int.ofNat (2 ^ (w - 1))) else 0

/-- Exact concrete `w`-bit two's-complement or unsigned wraparound reduction
    matching `zero_ir::ElemTy::cast_i64`. -/
def wrapInt (x : Int) (w : Nat) (signed : Bool) : Int :=
  natBase w signed + (x - natBase w signed) % wrapPeriod w

/-- Exact interval image computed by `zero_ir::wrap_domain_to_ty`.
    When both endpoints fall in the same modular bucket (`bLo == bHi`), the
    wrapped endpoints preserve order; when the interval crosses a modular
    boundary (`bLo != bHi`), it widens soundly to `[natBase, natBase + 2^w - 1]`. -/
def wrapBucket (iv : WrapInterval) : Prod Int Int :=
  if iv.hi < iv.lo then
    (1, 0)
  else
    let p := wrapPeriod iv.tyBits
    let b := natBase iv.tyBits iv.signed
    let bLo := (iv.lo - b) / p
    let bHi := (iv.hi - b) / p
    if bLo == bHi then
      (wrapInt iv.lo iv.tyBits iv.signed, wrapInt iv.hi iv.tyBits iv.signed)
    else
      (b, b + p - 1)

theorem wrapPeriod_pos (w : Nat) : 0 < wrapPeriod w := by
  unfold wrapPeriod
  have hp : 0 < 2 ^ w := Nat.pow_pos (by decide : 0 < 2)
  exact Int.natCast_pos.mpr hp

/-- Universal soundness of `wrapBucket` (matching `zero_ir::wrap_domain_to_ty`):
    for EVERY `iv : WrapInterval`, EVERY `x` in `[iv.lo, iv.hi]`, and EVERY
    bitwidth `w >= 1`, the concrete wrapped value `wrapInt x w signed` lies
    inside `wrapBucket iv`. -/
theorem wrap_domain_sound
    (iv : WrapInterval) (x : Int)
    (hw : 1 <= iv.tyBits)
    (hlo : iv.lo <= x)
    (hhi : x <= iv.hi) :
    (wrapBucket iv).1 <= wrapInt x iv.tyBits iv.signed /\
      wrapInt x iv.tyBits iv.signed <= (wrapBucket iv).2 := by
  have _ := hw
  have hp : 0 < wrapPeriod iv.tyBits := wrapPeriod_pos iv.tyBits
  have h_nempty : Not (iv.hi < iv.lo) := by omega
  unfold wrapBucket
  simp only [h_nempty, reduceIte]
  have h_x_lo : 0 <= (x - natBase iv.tyBits iv.signed) % wrapPeriod iv.tyBits :=
    Int.emod_nonneg _ (Int.ne_of_gt hp)
  have h_x_hi : (x - natBase iv.tyBits iv.signed) % wrapPeriod iv.tyBits < wrapPeriod iv.tyBits :=
    Int.emod_lt_of_pos _ hp
  split
  . rename_i hbuck
    have hq_eq :
        (iv.lo - natBase iv.tyBits iv.signed) / wrapPeriod iv.tyBits =
        (iv.hi - natBase iv.tyBits iv.signed) / wrapPeriod iv.tyBits :=
      beq_iff_eq.mp hbuck
    have hq_lo :
        (iv.lo - natBase iv.tyBits iv.signed) / wrapPeriod iv.tyBits <=
        (x - natBase iv.tyBits iv.signed) / wrapPeriod iv.tyBits :=
      Int.ediv_le_ediv hp (by omega)
    have hq_hi :
        (x - natBase iv.tyBits iv.signed) / wrapPeriod iv.tyBits <=
        (iv.hi - natBase iv.tyBits iv.signed) / wrapPeriod iv.tyBits :=
      Int.ediv_le_ediv hp (by omega)
    have hq_x :
        (x - natBase iv.tyBits iv.signed) / wrapPeriod iv.tyBits =
        (iv.lo - natBase iv.tyBits iv.signed) / wrapPeriod iv.tyBits := by omega
    have hd_lo := Int.mul_ediv_add_emod (iv.lo - natBase iv.tyBits iv.signed) (wrapPeriod iv.tyBits)
    have hd_x := Int.mul_ediv_add_emod (x - natBase iv.tyBits iv.signed) (wrapPeriod iv.tyBits)
    have hd_hi := Int.mul_ediv_add_emod (iv.hi - natBase iv.tyBits iv.signed) (wrapPeriod iv.tyBits)
    rw [hq_x] at hd_x
    rw [<- hq_eq] at hd_hi
    unfold wrapInt
    omega
  . unfold wrapInt
    omega

/-- Concrete witness that `wrapBucket [-1, 0]` on `U32` captures `wrapInt (-1) = 2^32 - 1`. -/
theorem wrap_u32_negative_contained :
    (wrapBucket ({ lo := -1, hi := 0, tyBits := 32, signed := false } : WrapInterval)).1 <= wrapInt (-1) 32 false /\
      wrapInt (-1) 32 false <= (wrapBucket ({ lo := -1, hi := 0, tyBits := 32, signed := false } : WrapInterval)).2 /\
      wrapInt (-1) 32 false = 4294967295 := by
  have h := wrap_domain_sound ({ lo := -1, hi := 0, tyBits := 32, signed := false } : WrapInterval) (-1) (by decide) (by decide) (by decide)
  refine And.intro h.1 (And.intro h.2 ?_)
  decide

/-- Concrete witness that `wrapBucket [127, 128]` on `I8` captures `wrapInt 128 = -128`. -/
theorem wrap_i8_overflow_contained :
    (wrapBucket ({ lo := 127, hi := 128, tyBits := 8, signed := true } : WrapInterval)).1 <= wrapInt 128 8 true /\
      wrapInt 128 8 true <= (wrapBucket ({ lo := 127, hi := 128, tyBits := 8, signed := true } : WrapInterval)).2 /\
      wrapInt 128 8 true = -128 := by
  have h := wrap_domain_sound ({ lo := 127, hi := 128, tyBits := 8, signed := true } : WrapInterval) 128 (by decide) (by decide) (by decide)
  refine And.intro h.1 (And.intro h.2 ?_)
  decide

-- ============================================================================
-- 2. Safety Obligations, Guard Dominance, and `checkRegionSafety`
-- ============================================================================

/-- Safety obligations checked by `zero-tcb::check_safety`. -/
inductive SafetyObligation where
  | oob (opPos bufVar idxVar lenVar : Nat)
  | divZero (opPos numVar denVar : Nat) (signedMin : Int)
  | shiftWidth (opPos shiftVar width : Nat)
  | guardDom (guardPos opPos : Nat)
  deriving DecidableEq, Repr

/-- Proof-token guard binding attaching a dominating guard position to an op. -/
structure GuardBinding where
  guardPos : Nat
  opPos : Nat
  deriving DecidableEq, Repr

/-- Operational instructions inside an RVSDG region with schedule positions. -/
inductive RegionOp where
  | guardBounds (guardPos idxVar lenVar : Nat)
  | load (opPos bufVar idxVar lenVar : Nat) (guardPos : Option Nat)
  | divOp (opPos numVar denVar : Nat) (signedMin : Int)
  | shiftOp (opPos valVar shiftVar width : Nat)
  deriving DecidableEq, Repr

/-- RVSDG region model combining scheduled operations, proof-token guards,
    and explicit safety obligations. -/
structure Region where
  ops : List RegionOp
  proofGuards : List GuardBinding
  obligations : List SafetyObligation
  deriving DecidableEq, Repr

/-- Abstract witness mapping each variable to an interval `[lo, hi]` and
    optional pairwise difference-bound matrix constraints `u - v <= c`. -/
structure RegionWitness where
  doms : Nat -> Prod Int Int
  diffBounds : Nat -> Nat -> Option Int

/-- Concrete runtime valuation satisfies `wit` when every variable lies in its
    witness interval and every recorded DBM edge `u - v <= c` holds. -/
def WitnessSound (wit : RegionWitness) (env : Nat -> Int) : Prop :=
  (forall v : Nat, (wit.doms v).1 <= env v /\ env v <= (wit.doms v).2) /\
    (forall u v : Nat, forall c : Int, wit.diffBounds u v = some c -> env u - env v <= c)

/-- Strict intra-region schedule dominance matching `Function::guard_dominates`. -/
def guardDominates (guardPos opPos : Nat) : Bool :=
  decide (guardPos < opPos)

/-- Executable check for one `SafetyObligation` under `wit`, mirroring
    `check_buf_access`, `check_div_rem`, `check_shift`, and `guard_dominates`. -/
def checkObligation (wit : RegionWitness) (ob : SafetyObligation) : Bool :=
  match ob with
  | .oob _opPos _bufVar idxVar lenVar =>
    let di := wit.doms idxVar
    let dl := wit.doms lenVar
    let nonneg := decide (0 <= di.1)
    let dbmOk :=
      match wit.diffBounds idxVar lenVar with
      | some c => decide (c <= -1)
      | none => false
    let ivOk := decide (di.2 < dl.1)
    nonneg && (dbmOk || ivOk)
  | .divZero _opPos numVar denVar signedMin =>
    let dl := wit.doms numVar
    let dr := wit.doms denVar
    let noZero := decide (dr.2 < 0) || decide (0 < dr.1)
    let noOverflow :=
      !(decide (dl.1 <= signedMin) && decide (signedMin <= dl.2) &&
        decide (dr.1 <= -1) && decide (-1 <= dr.2))
    noZero && noOverflow
  | .shiftWidth _opPos shiftVar width =>
    let ds := wit.doms shiftVar
    decide (0 < width) && decide (0 <= ds.1) && decide (ds.2 < Int.ofNat width)
  | .guardDom guardPos opPos =>
    guardDominates guardPos opPos

/-- Executable safety check for a single `RegionOp`. -/
def checkOpSafety (wit : RegionWitness) (op : RegionOp) : Bool :=
  match op with
  | .guardBounds _guardPos _idxVar _lenVar => true
  | .load opPos bufVar idxVar lenVar guardOpt =>
    let oobOk := checkObligation wit (.oob opPos bufVar idxVar lenVar)
    let domOk :=
      match guardOpt with
      | some gp => guardDominates gp opPos
      | none => true
    oobOk && domOk
  | .divOp opPos numVar denVar signedMin =>
    checkObligation wit (.divZero opPos numVar denVar signedMin)
  | .shiftOp opPos _valVar shiftVar width =>
    checkObligation wit (.shiftWidth opPos shiftVar width)

/-- Executable region safety checker mirroring `zero-tcb::check_safety`. -/
def checkRegionSafety (reg : Region) (wit : RegionWitness) : Bool :=
  reg.proofGuards.all (fun gb => guardDominates gb.guardPos gb.opPos) &&
    reg.obligations.all (checkObligation wit) &&
    reg.ops.all (checkOpSafety wit)

/-- Concrete safety property for an individual obligation under valuation `env`. -/
def ObligationSafe (env : Nat -> Int) : SafetyObligation -> Prop
  | .oob _opPos _bufVar idxVar lenVar =>
    0 <= env idxVar /\ env idxVar < env lenVar
  | .divZero _opPos numVar denVar signedMin =>
    Ne (env denVar) 0 /\ Not (env numVar = signedMin /\ env denVar = -1)
  | .shiftWidth _opPos shiftVar width =>
    0 < width /\ 0 <= env shiftVar /\ env shiftVar < Int.ofNat width
  | .guardDom guardPos opPos =>
    guardPos < opPos

/-- All proof guards and obligations in `reg` hold concretely under `env`. -/
def AllObligationsSafe (reg : Region) (env : Nat -> Int) : Prop :=
  (forall gb, Membership.mem reg.proofGuards gb -> gb.guardPos < gb.opPos) /\
    (forall ob, Membership.mem reg.obligations ob -> ObligationSafe env ob)

/-- Concrete operational fault classification matching `zero_ir::DangerSignal`. -/
inductive FaultKind where
  | faultOob
  | faultDiv0
  | faultShift
  | faultHoistedPastGuard
  | faultRegisterClobber
  | faultRewriteUnsound
  deriving DecidableEq, Repr

/-- Concrete execution outcome of evaluating an RVSDG region or op. -/
inductive ExecStatus where
  | ok
  | fault (kind : FaultKind)
  deriving DecidableEq, Repr

/-- Concrete operational semantics for one `RegionOp` under concrete `env`. -/
def execRegionOp (env : Nat -> Int) (op : RegionOp) : ExecStatus :=
  match op with
  | .guardBounds _ _ _ => .ok
  | .load opPos _ idxVar lenVar guardOpt =>
    match guardOpt with
    | some gp =>
      if gp < opPos then
        if 0 <= env idxVar /\ env idxVar < env lenVar then .ok else .fault .faultOob
      else
        .fault .faultHoistedPastGuard
    | none =>
      if 0 <= env idxVar /\ env idxVar < env lenVar then .ok else .fault .faultOob
  | .divOp _ numVar denVar signedMin =>
    if Ne (env denVar) 0 /\ Not (env numVar = signedMin /\ env denVar = -1) then
      .ok
    else
      .fault .faultDiv0
  | .shiftOp _ _ shiftVar width =>
    if 0 < width /\ 0 <= env shiftVar /\ env shiftVar < Int.ofNat width then
      .ok
    else
      .fault .faultShift

/-- Concrete operational semantics for a sequence of region operations. -/
def execOps (env : Nat -> Int) : List RegionOp -> ExecStatus
  | [] => .ok
  | op :: rest =>
    match execRegionOp env op with
    | .ok => execOps env rest
    | .fault k => .fault k

/-- Concrete operational execution of a full `Region`: checks proof-token
    dominance across all bound guards and executes every operation in order. -/
def execRegion (reg : Region) (env : Nat -> Int) : ExecStatus :=
  if reg.proofGuards.all (fun gb => guardDominates gb.guardPos gb.opPos) then
    execOps env reg.ops
  else
    .fault .faultHoistedPastGuard

private theorem checkObligation_sound
    (wit : RegionWitness) (env : Nat -> Int)
    (hs : WitnessSound wit env) (ob : SafetyObligation)
    (hchk : checkObligation wit ob = true) :
    ObligationSafe env ob := by
  cases hs with | intro hdom hdbm =>
  cases ob with
  | oob opPos bufVar idxVar lenVar =>
    unfold checkObligation at hchk
    simp only [Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq] at hchk
    cases hchk with | intro hnn hbound =>
    have hi := hdom idxVar
    have hl := hdom lenVar
    refine And.intro (by omega) ?_
    rcases hbound with h_dbm | h_iv
    . cases hdiff : wit.diffBounds idxVar lenVar with
      | none => simp [hdiff] at h_dbm
      | some c =>
        simp [hdiff] at h_dbm
        have hc := hdbm idxVar lenVar c hdiff
        omega
    . omega
  | divZero opPos numVar denVar signedMin =>
    unfold checkObligation at hchk
    simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true',
      Bool.and_eq_false_iff, decide_eq_true_eq, decide_eq_false_iff_not] at hchk
    cases hchk with | intro h_nz h_nov =>
    have hn := hdom numVar
    have hd := hdom denVar
    refine And.intro (by cases h_nz with | inl h1 => omega | inr h2 => omega) ?_
    intro h_pair
    have h_num := h_pair.1
    have h_den := h_pair.2
    omega
  | shiftWidth opPos shiftVar width =>
    unfold checkObligation at hchk
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hchk
    cases hchk with | intro hwl hhi =>
    cases hwl with | intro hw hlo =>
    have hs_dom := hdom shiftVar
    exact And.intro hw (And.intro (by omega) (by omega))
  | guardDom guardPos opPos =>
    unfold checkObligation guardDominates at hchk
    simp only [decide_eq_true_eq] at hchk
    exact hchk

private theorem execRegionOp_ok_of_check
    (wit : RegionWitness) (env : Nat -> Int)
    (hs : WitnessSound wit env) (op : RegionOp)
    (hchk : checkOpSafety wit op = true) :
    execRegionOp env op = .ok := by
  cases op with
  | guardBounds _ _ _ => rfl
  | load opPos bufVar idxVar lenVar guardOpt =>
    unfold checkOpSafety at hchk
    simp only [Bool.and_eq_true] at hchk
    cases hchk with | intro hoob hdom_b =>
    have h_safe := checkObligation_sound wit env hs (.oob opPos bufVar idxVar lenVar) hoob
    unfold ObligationSafe at h_safe
    unfold execRegionOp
    cases guardOpt with
    | none => simp [h_safe]
    | some gp =>
      unfold guardDominates at hdom_b
      simp only [decide_eq_true_eq] at hdom_b
      simp [hdom_b, h_safe]
  | divOp opPos numVar denVar signedMin =>
    unfold checkOpSafety at hchk
    have h_safe := checkObligation_sound wit env hs (.divZero opPos numVar denVar signedMin) hchk
    unfold ObligationSafe at h_safe
    unfold execRegionOp
    simp [h_safe]
  | shiftOp opPos valVar shiftVar width =>
    unfold checkOpSafety at hchk
    have h_safe := checkObligation_sound wit env hs (.shiftWidth opPos shiftVar width) hchk
    unfold ObligationSafe at h_safe
    have hw := h_safe.1
    have hlo := h_safe.2.1
    have hhi := h_safe.2.2
    change env shiftVar < (width : Int) at hhi
    unfold execRegionOp
    simp [hw, hlo, hhi]

private theorem execOps_ok_of_all
    (wit : RegionWitness) (env : Nat -> Int)
    (hs : WitnessSound wit env) :
    forall ops : List RegionOp,
      ops.all (checkOpSafety wit) = true -> execOps env ops = .ok
  | [], _ => rfl
  | op :: rest, hall => by
    simp only [List.all_cons, Bool.and_eq_true] at hall
    have hop := execRegionOp_ok_of_check wit env hs op hall.1
    unfold execOps
    rw [hop]
    exact execOps_ok_of_all wit env hs rest hall.2

/-- Soundness of `checkRegionSafety` (matching `zero-tcb::check_safety`):
    if `checkRegionSafety reg wit = true`, then for every concrete valuation
    satisfying `wit`, ALL obligations and proof guards hold AND concrete
    execution is completely fault-free (zero OOB, zero Div0, zero bad shift,
    and zero hoisted load past guard). -/
theorem check_safety_sound
    (reg : Region) (wit : RegionWitness) (env : Nat -> Int)
    (hs : WitnessSound wit env)
    (hchk : checkRegionSafety reg wit = true) :
    AllObligationsSafe reg env /\ execRegion reg env = .ok := by
  unfold checkRegionSafety at hchk
  simp only [Bool.and_eq_true, List.all_eq_true] at hchk
  cases hchk with | intro hgo hops =>
  cases hgo with | intro hguards hobs =>
  refine And.intro (And.intro ?_ ?_) ?_
  . intro gb hgb
    have hgb_b := hguards gb hgb
    unfold guardDominates at hgb_b
    exact decide_eq_true_eq.mp hgb_b
  . intro ob hob
    exact checkObligation_sound wit env hs ob (hobs ob hob)
  . unfold execRegion
    have hguards_all : reg.proofGuards.all (fun gb => guardDominates gb.guardPos gb.opPos) = true :=
      List.all_eq_true.mpr hguards
    simp only [hguards_all, reduceIte]
    exact execOps_ok_of_all wit env hs reg.ops (List.all_eq_true.mpr hops)

/-- Counterexample lemma: any hoisted load (`opPos <= guardPos`) registered in
    `reg.proofGuards` causes `checkRegionSafety` to reject (`false`) and
    `execRegion` to fail closed with `FaultKind.faultHoistedPastGuard`. -/
theorem hoisted_load_rejected
    (reg : Region) (wit : RegionWitness) (env : Nat -> Int)
    (gb : GuardBinding) (hgb : Membership.mem reg.proofGuards gb)
    (hhoist : gb.opPos <= gb.guardPos) :
    checkRegionSafety reg wit = false /\
      execRegion reg env = .fault .faultHoistedPastGuard := by
  have hdom_false : guardDominates gb.guardPos gb.opPos = false := by
    unfold guardDominates
    exact decide_eq_false (Nat.not_lt.mpr hhoist)
  have hall_false : reg.proofGuards.all (fun g => guardDominates g.guardPos g.opPos) = false := by
    cases h_all : reg.proofGuards.all (fun g => guardDominates g.guardPos g.opPos) with
    | false => rfl
    | true =>
      have h_t := (List.all_eq_true.mp h_all) gb hgb
      rw [hdom_false] at h_t
      cases h_t
  refine And.intro ?_ ?_
  . unfold checkRegionSafety
    simp [hall_false]
  . unfold execRegion
    simp [hall_false]

-- ============================================================================
-- 3. Rewrite Trace Verification (`RewriteRule`, `checkRewriteTrace`)
-- ============================================================================

/-- Rewrite rules matching `zero_ir::AxiomId` verified in `zero-tcb::check_rewrites`. -/
inductive RewriteRule where
  | addZero
  | subSelf
  | mulPow2
  | divPow2
  | barrettUnsigned
  | mersenneRem
  | dbmBoundsElim
  | vpackuswbSafe
  | zigzagEncode
  deriving DecidableEq, Repr

/-- Expressions targeted by verified rewrite rules. -/
inductive RewriteExpr where
  | var (id : Nat)
  | constInt (val : Int)
  | add (lhs rhs : RewriteExpr)
  | sub (lhs rhs : RewriteExpr)
  | mul (lhs rhs : RewriteExpr)
  | shlNat (x k : Nat)
  | shrNat (x k : Nat)
  | divNat (x d : Nat)
  | barrettDivNat (x m s : Nat)
  | remNat (x d : Nat)
  | mersenneFold (x k : Nat)
  | clampU8 (x : Nat)
  | zigzag (x : Nat)
  | boundsCheck (idx len : Nat)
  deriving DecidableEq, Repr

/-- Side conditions checked against `RegionWitness` in `check_rewrites`. -/
inductive SideCondition where
  | inRange (varId : Nat) (lo hi : Int)
  | nonNeg (varId : Nat)
  | dbmDiffLe (lhs rhs : Nat) (bound : Int)
  | barrettValid (divisor maxX mulConst shift : Nat)
  | mersenneValid (k maxX : Nat)
  deriving DecidableEq, Repr

/-- Single rewrite step in a `RewriteTrace`. -/
structure RewriteStep where
  rule : RewriteRule
  beforeExpr : RewriteExpr
  afterExpr : RewriteExpr
  sideConds : List SideCondition
  deriving DecidableEq, Repr

/-- Concrete semantic evaluator for `RewriteExpr` under integer environment `env`. -/
def evalRewriteExpr (env : Nat -> Int) : RewriteExpr -> Int
  | .var id => env id
  | .constInt v => v
  | .add l r => evalRewriteExpr env l + evalRewriteExpr env r
  | .sub l r => evalRewriteExpr env l - evalRewriteExpr env r
  | .mul l r => evalRewriteExpr env l * evalRewriteExpr env r
  | .shlNat x k => Int.ofNat ((env x).toNat * 2 ^ k)
  | .shrNat x k => Int.ofNat ((env x).toNat / 2 ^ k)
  | .divNat x d => Int.ofNat ((env x).toNat / d)
  | .barrettDivNat x m s => Int.ofNat (((env x).toNat * m) / 2 ^ s)
  | .remNat x d => Int.ofNat ((env x).toNat % d)
  | .mersenneFold x k =>
    let f := (env x).toNat / 2 ^ k + (env x).toNat % 2 ^ k
    let m := 2 ^ k - 1
    Int.ofNat (if m <= f then f - m else f)
  | .clampU8 x => min (max (env x) 0) 255
  | .zigzag x => if 0 <= env x then 2 * env x else -2 * env x - 1
  | .boundsCheck idx len => if 0 <= env idx /\ env idx < env len then 1 else 0

/-- Executable side-condition checker against `RegionWitness`. -/
def checkSideCond (wit : RegionWitness) (sc : SideCondition) : Bool :=
  match sc with
  | .inRange v lo hi =>
    let d := wit.doms v
    decide (lo <= d.1) && decide (d.2 <= hi)
  | .nonNeg v =>
    decide (0 <= (wit.doms v).1)
  | .dbmDiffLe u v bound =>
    match wit.diffBounds u v with
    | some c => decide (c <= bound)
    | none => false
  | .barrettValid d maxX m s =>
    decide (3 <= d) &&
      decide (2 ^ s <= m * d) &&
      decide ((maxX / d) * (m * d - 2 ^ s) + (d - 1) * m < 2 ^ s)
  | .mersenneValid k maxX =>
    decide (2 <= k) && decide (maxX < 2 ^ (2 * k) - 1)

/-- Executable rewrite-step checker mirroring `zero-tcb::check_rewrites`. -/
def checkRewriteStep (wit : RegionWitness) (step : RewriteStep) : Bool :=
  match step.rule with
  | .addZero =>
    match step.beforeExpr, step.afterExpr with
    | .add (.var x) (.constInt c), .var y => decide (x = y) && decide (c = 0)
    | _, _ => false
  | .subSelf =>
    match step.beforeExpr, step.afterExpr with
    | .sub (.var x) (.var y), .constInt c => decide (x = y) && decide (c = 0)
    | _, _ => false
  | .mulPow2 =>
    match step.beforeExpr, step.afterExpr with
    | .mul (.var x) (.constInt c), .shlNat y k =>
      decide (x = y) && checkSideCond wit (.nonNeg x) && decide (c = Int.ofNat (2 ^ k))
    | _, _ => false
  | .divPow2 =>
    match step.beforeExpr, step.afterExpr with
    | .divNat x d, .shrNat y k =>
      decide (x = y) && checkSideCond wit (.nonNeg x) && decide (d = 2 ^ k)
    | _, _ => false
  | .barrettUnsigned =>
    match step.beforeExpr, step.afterExpr with
    | .divNat x d, .barrettDivNat y m s =>
      decide (x = y) &&
        step.sideConds.any (fun sc =>
          match sc with
          | .barrettValid d' maxX m' s' =>
            decide (d' = d) && decide (m' = m) && decide (s' = s) &&
              checkSideCond wit (.barrettValid d maxX m s) &&
              checkSideCond wit (.inRange x 0 (Int.ofNat maxX))
          | _ => false)
    | _, _ => false
  | .mersenneRem =>
    match step.beforeExpr, step.afterExpr with
    | .remNat x d, .mersenneFold y k =>
      decide (x = y) &&
        step.sideConds.any (fun sc =>
          match sc with
          | .mersenneValid k' maxX =>
            decide (k' = k) && decide (d = 2 ^ k - 1) &&
              checkSideCond wit (.mersenneValid k maxX) &&
              checkSideCond wit (.inRange x 0 (Int.ofNat maxX))
          | _ => false)
    | _, _ => false
  | .dbmBoundsElim =>
    match step.beforeExpr, step.afterExpr with
    | .boundsCheck idx len, .constInt c =>
      decide (c = 1) && checkSideCond wit (.nonNeg idx) && checkSideCond wit (.dbmDiffLe idx len (-1))
    | _, _ => false
  | .vpackuswbSafe =>
    match step.beforeExpr, step.afterExpr with
    | .clampU8 x, .var y =>
      decide (x = y) && checkSideCond wit (.inRange x 0 255)
    | _, _ => false
  | .zigzagEncode =>
    match step.beforeExpr, step.afterExpr with
    | .zigzag x, .zigzag y =>
      decide (x = y) && checkSideCond wit (.inRange x (-128) 127)
    | _, _ => false

/-- Executable rewrite-trace verifier over a list of `RewriteStep`s. -/
def checkRewriteTrace (wit : RegionWitness) (trace : List RewriteStep) : Bool :=
  trace.all (checkRewriteStep wit)

private theorem barrett_div_nat_exact
    (x maxX d m s : Nat)
    (hd : 3 <= d)
    (hx : x <= maxX)
    (hm_lo : 2 ^ s <= m * d)
    (h_err : (maxX / d) * (m * d - 2 ^ s) + (d - 1) * m < 2 ^ s) :
    (x * m) / 2 ^ s = x / d := by
  have hd_pos : 0 < d := Nat.lt_of_lt_of_le (by decide : 0 < 3) hd
  have h2s_pos : 0 < 2 ^ s := Nat.pow_pos (by decide : 0 < 2)
  have hq_le : x / d <= maxX / d := Nat.div_le_div_right hx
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
    have h1 : (x / d) * (m * d - 2 ^ s) <= (maxX / d) * (m * d - 2 ^ s) :=
      Nat.mul_le_mul_right _ hq_le
    have h2 : (x % d) * m <= (d - 1) * m :=
      Nat.mul_le_mul_right _ hr_le
    omega
  rw [h_xm, Nat.mul_add_div h2s_pos]
  have h_zero : ((x / d) * (m * d - 2 ^ s) + (x % d) * m) / 2 ^ s = 0 :=
    Nat.div_eq_of_lt h_rem_bound
  omega

private theorem mersenne_fold_exact (x k : Nat) (hk : 2 <= k) (hx : x < 2 ^ (2 * k) - 1) :
    (let f := x / 2 ^ k + x % 2 ^ k
     let m := 2 ^ k - 1
     if m <= f then f - m else f) = x % (2 ^ k - 1) := by
  have h2k_ge : 4 <= 2 ^ k := by
    have hpow : 2 ^ 2 <= 2 ^ k := Nat.pow_le_pow_right (by decide : 0 < 2) hk
    simpa using hpow
  have h2k_pos : 0 < 2 ^ k := by omega
  have hpow2 : 2 ^ (2 * k) = 2 ^ k * 2 ^ k := by
    rw [Nat.two_mul, Nat.pow_add]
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
  have h_mod : (x / 2 ^ k + x % 2 ^ k) % (2 ^ k - 1) = x % (2 ^ k - 1) := by
    have h_m := Nat.add_mul_mod_self_left (x / 2 ^ k + x % 2 ^ k) (2 ^ k - 1) (x / 2 ^ k)
    rw [h_eq] at h_m
    exact h_m.symm
  have h_rem_lt : x % 2 ^ k < 2 ^ k := Nat.mod_lt x h2k_pos
  have h_lt_two_m : x / 2 ^ k + x % 2 ^ k < 2 * (2 ^ k - 1) := by
    by_cases hq : x / 2 ^ k < 2 ^ k - 1
    . omega
    . have hq_ge : 2 ^ k - 1 <= x / 2 ^ k := Nat.le_of_not_lt hq
      have hx_bound : 2 ^ k * (x / 2 ^ k) + x % 2 ^ k < 2 ^ k * 2 ^ k - 1 := by
        rw [h_decomp, <- hpow2]
        exact hx
      have hq_le : x / 2 ^ k <= 2 ^ k - 1 := by
        have h_mul_lt : 2 ^ k * (x / 2 ^ k) < 2 ^ k * 2 ^ k := by omega
        have hq_lt : x / 2 ^ k < 2 ^ k := Nat.lt_of_mul_lt_mul_left h_mul_lt
        omega
      have hq_eq : x / 2 ^ k = 2 ^ k - 1 := Nat.le_antisymm hq_le hq_ge
      have h_prod : 2 ^ k * (2 ^ k - 1) = 2 ^ k * 2 ^ k - 2 ^ k := by
        rw [Nat.mul_sub_left_distrib, Nat.mul_one]
      rw [hq_eq, h_prod] at hx_bound
      omega
  rw [<- h_mod]
  change (if 2 ^ k - 1 <= x / 2 ^ k + x % 2 ^ k
    then x / 2 ^ k + x % 2 ^ k - (2 ^ k - 1)
    else x / 2 ^ k + x % 2 ^ k) = (x / 2 ^ k + x % 2 ^ k) % (2 ^ k - 1)
  by_cases hmf : 2 ^ k - 1 <= x / 2 ^ k + x % 2 ^ k
  . simp only [hmf, reduceIte]
    have h_f_sub :
        (x / 2 ^ k + x % 2 ^ k - (2 ^ k - 1)) + (2 ^ k - 1) * 1 =
        x / 2 ^ k + x % 2 ^ k := by omega
    have h_m := Nat.add_mul_mod_self_left
      (x / 2 ^ k + x % 2 ^ k - (2 ^ k - 1)) (2 ^ k - 1) 1
    rw [h_f_sub] at h_m
    rw [h_m]
    exact (Nat.mod_eq_of_lt (by omega : x / 2 ^ k + x % 2 ^ k - (2 ^ k - 1) < 2 ^ k - 1)).symm
  . simp only [hmf, reduceIte]
    exact (Nat.mod_eq_of_lt (by omega)).symm

/-- Semantic preservation across a single verified rewrite step. -/
theorem check_rewrite_step_sound
    (wit : RegionWitness) (env : Nat -> Int) (step : RewriteStep)
    (hs : WitnessSound wit env)
    (hchk : checkRewriteStep wit step = true) :
    evalRewriteExpr env step.beforeExpr = evalRewriteExpr env step.afterExpr := by
  cases hs with | intro hdom hdbm =>
  cases hrule : step.rule <;> simp [checkRewriteStep, hrule] at hchk
  . -- addZero
    cases step with | mk _ bef aft scs =>
    cases bef <;> cases aft <;> simp at hchk
    rename_i lhs rhs y
    cases lhs <;> cases rhs <;> simp at hchk
    rename_i x c
    cases hchk with | intro hxy hc =>
    subst hxy hc
    simp [evalRewriteExpr]
  . -- subSelf
    cases step with | mk _ bef aft scs =>
    cases bef <;> cases aft <;> simp at hchk
    rename_i lhs rhs c
    cases lhs <;> cases rhs <;> simp at hchk
    rename_i x y
    cases hchk with | intro hxy hc =>
    subst hxy hc
    simp [evalRewriteExpr]
  . -- mulPow2
    cases step with | mk _ bef aft scs =>
    cases bef <;> cases aft <;> simp at hchk
    rename_i lhs rhs y k
    cases lhs <;> cases rhs <;> simp at hchk
    rename_i x c
    cases hchk with | intro hxyn hc =>
    cases hxyn with | intro hxy hnn =>
    subst hxy hc
    unfold checkSideCond at hnn
    have hnn_d : 0 <= (wit.doms x).1 := decide_eq_true_eq.mp hnn
    have hdx := hdom x
    have hx_nn : 0 <= env x := by omega
    have h_toNat : Int.ofNat (env x).toNat = env x := Int.toNat_of_nonneg hx_nn
    simp only [evalRewriteExpr]
    rw [<- h_toNat]
    rfl
  . -- divPow2
    cases step with | mk _ bef aft scs =>
    cases bef <;> cases aft <;> simp at hchk
    rename_i x d y k
    cases hchk with | intro hxyn hd =>
    cases hxyn with | intro hxy _hnn =>
    subst hxy hd
    unfold evalRewriteExpr
    rfl
  . -- barrettUnsigned
    cases step with | mk _ bef aft scs =>
    cases bef <;> cases aft <;> simp at hchk
    rename_i x d y m s
    cases hchk with | intro hxy hex =>
    cases hex with | intro sc hex2 =>
    cases hex2 with | intro _hsc_mem hsc =>
    subst hxy
    cases sc with
    | barrettValid d' maxX m' s' =>
      simp only [Bool.and_eq_true, decide_eq_true_eq] at hsc
      have hd_eq := hsc.1.1.1.1
      have hm_eq := hsc.1.1.1.2
      have hs_eq := hsc.1.1.2
      have hbv := hsc.1.2
      have hxr := hsc.2
      subst hd_eq hm_eq hs_eq
      unfold checkSideCond at hbv hxr
      simp only [Bool.and_eq_true, decide_eq_true_eq] at hbv hxr
      have hd3 := hbv.1.1
      have hmd := hbv.1.2
      have herr := hbv.2
      have hdx := hdom x
      have hx_le : (env x).toNat <= maxX := by omega
      have hexact := barrett_div_nat_exact (env x).toNat maxX d' m' s' hd3 hx_le hmd herr
      unfold evalRewriteExpr
      rw [hexact]
    | inRange _ _ _ => simp at hsc
    | nonNeg _ => simp at hsc
    | dbmDiffLe _ _ _ => simp at hsc
    | mersenneValid _ _ => simp at hsc
  . -- mersenneRem
    cases step with | mk _ bef aft scs =>
    cases bef <;> cases aft <;> simp at hchk
    rename_i x d y k
    cases hchk with | intro hxy hex =>
    cases hex with | intro sc hex2 =>
    cases hex2 with | intro _hsc_mem hsc =>
    subst hxy
    cases sc with
    | mersenneValid k' maxX =>
      simp only [Bool.and_eq_true, decide_eq_true_eq] at hsc
      have hk_eq := hsc.1.1.1
      have hd_eq := hsc.1.1.2
      have hmv := hsc.1.2
      have hxr := hsc.2
      subst hk_eq hd_eq
      unfold checkSideCond at hmv hxr
      simp only [Bool.and_eq_true, decide_eq_true_eq] at hmv hxr
      have hk2 := hmv.1
      have hmax := hmv.2
      have hdx := hdom x
      have hx_lt : (env x).toNat < 2 ^ (2 * k') - 1 := by omega
      have hexact := mersenne_fold_exact (env x).toNat k' hk2 hx_lt
      unfold evalRewriteExpr
      congr 1
      exact hexact.symm
    | inRange _ _ _ => simp at hsc
    | nonNeg _ => simp at hsc
    | dbmDiffLe _ _ _ => simp at hsc
    | barrettValid _ _ _ _ => simp at hsc
  . -- dbmBoundsElim
    cases step with | mk _ bef aft scs =>
    cases bef <;> cases aft <;> simp at hchk
    rename_i idx len c
    cases hchk with | intro hcn hdiff =>
    cases hcn with | intro hc_eq hnn =>
    subst hc_eq
    unfold checkSideCond at hnn hdiff
    have hnn_d : 0 <= (wit.doms idx).1 := decide_eq_true_eq.mp hnn
    have hidx := hdom idx
    have hlen := hdom len
    cases hdb : wit.diffBounds idx len with
    | none => simp [hdb] at hdiff
    | some bnd =>
      simp [hdb] at hdiff
      have h_env_diff := hdbm idx len bnd hdb
      unfold evalRewriteExpr
      have h_cond : 0 <= env idx /\ env idx < env len := by omega
      simp [h_cond]
  . -- vpackuswbSafe
    cases step with | mk _ bef aft scs =>
    cases bef <;> cases aft <;> simp at hchk
    rename_i x y
    cases hchk with | intro hxy hrng =>
    subst hxy
    unfold checkSideCond at hrng
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hrng
    have hdx := hdom x
    unfold evalRewriteExpr
    omega
  . -- zigzagEncode
    cases step with | mk _ bef aft scs =>
    cases bef <;> cases aft <;> simp at hchk
    rename_i x y
    cases hchk with | intro hxy _hrng =>
    subst hxy
    rfl

/-- Semantic preservation across an entire `RewriteTrace`. -/
def AllRewritesPreserveSem (trace : List RewriteStep) (env : Nat -> Int) : Prop :=
  forall step, Membership.mem trace step -> evalRewriteExpr env step.beforeExpr = evalRewriteExpr env step.afterExpr

theorem check_rewrites_sound
    (wit : RegionWitness) (trace : List RewriteStep) (env : Nat -> Int)
    (hs : WitnessSound wit env)
    (hchk : checkRewriteTrace wit trace = true) :
    AllRewritesPreserveSem trace env := by
  intro step hmem
  unfold checkRewriteTrace at hchk
  have hstep := (List.all_eq_true.mp hchk) step hmem
  exact check_rewrite_step_sound wit env step hs hstep

-- ============================================================================
-- 4. Register Allocation Disjointness (`RegAssign`, `checkRegMapDisjoint`)
-- ============================================================================

/-- SSA live range `[defPos, lastUsePos)` for `nodeId`. -/
structure LiveRange where
  nodeId : Nat
  defPos : Nat
  lastUsePos : Nat
  deriving DecidableEq, Repr

/-- Physical register assignment for one SSA value. -/
structure RegAssign where
  range : LiveRange
  physReg : Nat
  deriving DecidableEq, Repr

/-- Live predicate at schedule position `pos`: `r.defPos <= pos < r.lastUsePos`. -/
def liveAt (r : LiveRange) (pos : Nat) : Prop :=
  r.defPos <= pos /\ pos < r.lastUsePos

/-- Pairwise interference check matching `zero-tcb::check_pair_disjoint`. -/
def checkPairDisjoint (a b : RegAssign) : Bool :=
  if a.range.nodeId == b.range.nodeId then
    true
  else if a.physReg != b.physReg then
    true
  else
    !(decide (a.range.defPos < b.range.lastUsePos) &&
      decide (b.range.defPos < a.range.lastUsePos))

/-- Executable register-map verifier mirroring `zero-tcb::check_reg_map`:
    every assigned physical register lies strictly below `maxRegs`, and every
    pair of distinct SSA values with overlapping live ranges uses distinct
    physical registers. -/
def checkRegMapDisjoint (alloc : List RegAssign) (maxRegs : Nat) : Bool :=
  alloc.all (fun a => decide (a.physReg < maxRegs)) &&
    alloc.all (fun a => alloc.all (fun b => checkPairDisjoint a b))

/-- Every assigned register fits inside the architecture's budget. -/
def WithinBudget (alloc : List RegAssign) (maxRegs : Nat) : Prop :=
  forall a, Membership.mem alloc a -> a.physReg < maxRegs

/-- No two distinct simultaneously-live SSA nodes share a physical register. -/
def NoRegisterAliasing (alloc : List RegAssign) : Prop :=
  forall a, Membership.mem alloc a -> forall b, Membership.mem alloc b -> forall pos : Nat,
    Ne a.range.nodeId b.range.nodeId ->
    liveAt a.range pos ->
    liveAt b.range pos ->
    Ne a.physReg b.physReg

/-- Soundness of `checkRegMapDisjoint`: passing the checker guarantees zero
    register aliasing at every schedule position and strict budget compliance. -/
theorem check_regmap_sound
    (alloc : List RegAssign) (maxRegs : Nat)
    (hchk : checkRegMapDisjoint alloc maxRegs = true) :
    NoRegisterAliasing alloc /\ WithinBudget alloc maxRegs := by
  unfold checkRegMapDisjoint at hchk
  simp only [Bool.and_eq_true, List.all_eq_true] at hchk
  cases hchk with | intro hbud hdisj =>
  refine And.intro ?_ ?_
  . intro a ha b hb pos hne hla hlb hreg
    have hp := hdisj a ha b hb
    unfold checkPairDisjoint at hp
    have hne_b : (a.range.nodeId == b.range.nodeId) = false :=
      beq_false_of_ne hne
    have hreg_b : (a.physReg != b.physReg) = false := by
      simp [hreg]
    rw [hne_b, hreg_b] at hp
    simp only [Bool.false_eq_true, reduceIte, Bool.not_eq_true',
      Bool.and_eq_false_iff, decide_eq_false_iff_not] at hp
    unfold liveAt at hla hlb
    omega
  . intro a ha
    exact decide_eq_true_eq.mp (hbud a ha)

/-- Concrete register-file preservation: if `NoRegisterAliasing alloc` holds,
    writing the physical register of `a` at `pos` (`liveAt a.range pos`) never
    clobbers the physical register of any other live value `b` (`liveAt b.range pos`). -/
theorem regfile_write_preserves_live
    (alloc : List RegAssign) (rf : Nat -> Int)
    (a b : RegAssign) (pos : Nat) (val : Int)
    (h_no_alias : NoRegisterAliasing alloc)
    (ha : Membership.mem alloc a) (hb : Membership.mem alloc b)
    (hne : Ne a.range.nodeId b.range.nodeId)
    (hla : liveAt a.range pos) (hlb : liveAt b.range pos) :
    (fun r => if r == a.physReg then val else rf r) b.physReg = rf b.physReg := by
  have hreg_ne : Ne a.physReg b.physReg := h_no_alias a ha b hb pos hne hla hlb
  have hbeq : (b.physReg == a.physReg) = false := beq_false_of_ne hreg_ne.symm
  simp [hbeq]

/-- Counterexample lemma: if two distinct live assignments overlap at some
    schedule point `pos` and share the same physical register, `checkRegMapDisjoint`
    returns `false`. -/
theorem reg_aliasing_rejected
    (alloc : List RegAssign) (maxRegs : Nat)
    (a b : RegAssign) (pos : Nat)
    (ha : Membership.mem alloc a) (hb : Membership.mem alloc b)
    (hne : Ne a.range.nodeId b.range.nodeId)
    (hreg : a.physReg = b.physReg)
    (hla : liveAt a.range pos) (hlb : liveAt b.range pos) :
    checkRegMapDisjoint alloc maxRegs = false := by
  cases h : checkRegMapDisjoint alloc maxRegs with
  | false => rfl
  | true =>
    exfalso
    have h_no_alias := (check_regmap_sound alloc maxRegs h).1
    exact h_no_alias a ha b hb pos hne hla hlb hreg

-- ============================================================================
-- 5. End-to-End TCB Verifier Soundness Meta-Theorem (`tcb_verifier_sound`)
-- ============================================================================

/-- Combined executable TCB check uniting `checkRegionSafety`,
    `checkRewriteTrace`, and `checkRegMapDisjoint` (mirroring `zero_tcb::verify_all`). -/
def checkTcbAll
    (reg : Region)
    (wit : RegionWitness)
    (trace : List RewriteStep)
    (alloc : List RegAssign)
    (maxRegs : Nat) : Bool :=
  checkRegionSafety reg wit &&
    checkRewriteTrace wit trace &&
    checkRegMapDisjoint alloc maxRegs

/-- End-to-End TCB Soundness Meta-Theorem:
    Whenever the combined executable TCB verifier `checkTcbAll` accepts
    `(reg, wit, trace, alloc, maxRegs)`, then for EVERY concrete runtime
    valuation `env` satisfying `WitnessSound wit env`:
    1. Every safety obligation and proof guard in `reg` holds (`AllObligationsSafe`),
    2. Concrete operational execution of `reg` completes fault-free (`ExecStatus.ok`),
    3. Every rewrite step in `trace` preserves exact concrete semantics
       (`AllRewritesPreserveSem`), and
    4. The lowered physical register allocation has zero register aliasing and
       lies strictly within `maxRegs` (`NoRegisterAliasing /\ WithinBudget`). -/
theorem tcb_verifier_sound
    (reg : Region)
    (wit : RegionWitness)
    (trace : List RewriteStep)
    (alloc : List RegAssign)
    (maxRegs : Nat)
    (env : Nat -> Int)
    (hs : WitnessSound wit env)
    (hchk : checkTcbAll reg wit trace alloc maxRegs = true) :
    AllObligationsSafe reg env /\
      execRegion reg env = .ok /\
      AllRewritesPreserveSem trace env /\
      NoRegisterAliasing alloc /\
      WithinBudget alloc maxRegs := by
  unfold checkTcbAll at hchk
  simp only [Bool.and_eq_true] at hchk
  have hsafe := hchk.1.1
  have hrew := hchk.1.2
  have hreg := hchk.2
  have h_sf := check_safety_sound reg wit env hs hsafe
  have hobs := h_sf.1
  have hexec := h_sf.2
  have hsem := check_rewrites_sound wit trace env hs hrew
  have h_rm := check_regmap_sound alloc maxRegs hreg
  have halias := h_rm.1
  have hbud := h_rm.2
  exact And.intro hobs (And.intro hexec (And.intro hsem (And.intro halias hbud)))

-- ============================================================================
-- 6. Definite-Initialization CFG Verification (`def_init_no_ghost_reg`)
-- ============================================================================

/-- Lowered machine instruction abstraction for must-definite-initialization
    dataflow checking across physical registers (`verify_def_init`). -/
inductive DefInitInstr where
  | noop
  | op (srcs : List Nat) (dst : Option Nat)
  | branchIf (cond : Nat) (target : Nat)
  | jump (target : Nat)
  | ret (vals : List Nat)
  deriving DecidableEq, Repr

/-- Basic block of lowered instructions. -/
structure DefInitBlock where
  instrs : List DefInitInstr
  deriving DecidableEq, Repr

/-- Source physical registers read before writing destination. -/
def defInitSrcs : DefInitInstr -> List Nat
  | .noop => []
  | .op srcs _ => srcs
  | .branchIf cond _ => [cond]
  | .jump _ => []
  | .ret vals => vals

/-- Bounded universal quantifier over `0 .. n - 1` as a computable `Bool`. -/
def forallLt : Nat -> (Nat -> Bool) -> Bool
  | 0, _ => true
  | n + 1, p => p n && forallLt n p

theorem forallLt_spec :
    forall (n : Nat) (p : Nat -> Bool),
      forallLt n p = true <-> forall i, i < n -> p i = true
  | 0, p => by
    constructor
    . intro _ i hi
      omega
    . intro _
      rfl
  | n + 1, p => by
    constructor
    . intro h i hi
      unfold forallLt at h
      simp only [Bool.and_eq_true] at h
      by_cases heq : i = n
      . subst heq
        exact h.1
      . exact (forallLt_spec n p).mp h.2 i (by omega)
    . intro h
      unfold forallLt
      simp only [Bool.and_eq_true]
      refine And.intro (h n (Nat.lt_succ_self n)) ((forallLt_spec n p).mpr ?_)
      intro i hi
      exact h i (Nat.lt_succ_of_lt hi)

/-- Boolean subset check over register indices `< maxReg`: `sub <= sup`. -/
def regSetSubset (maxReg : Nat) (sub sup : Nat -> Bool) : Bool :=
  forallLt maxReg (fun r => !sub r || sup r)

theorem regSetSubset_spec
    (maxReg : Nat) (sub sup : Nat -> Bool)
    (h : regSetSubset maxReg sub sup = true) :
    forall r, r < maxReg -> sub r = true -> sup r = true := by
  intro r hr hsub
  unfold regSetSubset at h
  have hp := (forallLt_spec maxReg (fun x => !sub x || sup x)).mp h r hr
  simp [hsub] at hp
  exact hp

/-- Executable definite-initialization verifier for a remaining instruction
    suffix of block `blkIdx` starting from current defined set `cur`.
    Verifies every source register `< maxReg` is currently defined before any
    destination write, every jump/branch target is in-bounds with `inSets target <= cur`,
    and fallthrough past the end of `blkIdx` satisfies `inSets (blkIdx + 1) <= cur`. -/
def checkDefInitInstrs
    (numBlocks : Nat)
    (inSets : Nat -> Nat -> Bool)
    (maxReg : Nat)
    (blkIdx : Nat) :
    List DefInitInstr -> (Nat -> Bool) -> Bool
  | [], cur =>
    decide (blkIdx + 1 < numBlocks) && regSetSubset maxReg (inSets (blkIdx + 1)) cur
  | ins :: rest, cur =>
    let srcsOk := (defInitSrcs ins).all (fun s => decide (s < maxReg) && cur s)
    if !srcsOk then
      false
    else
      match ins with
      | .noop =>
        checkDefInitInstrs numBlocks inSets maxReg blkIdx rest cur
      | .op _ none =>
        checkDefInitInstrs numBlocks inSets maxReg blkIdx rest cur
      | .op _ (some d) =>
        let cur' := fun r => cur r || decide (r = d)
        checkDefInitInstrs numBlocks inSets maxReg blkIdx rest cur'
      | .branchIf _ target =>
        decide (target < numBlocks) &&
          regSetSubset maxReg (inSets target) cur &&
          checkDefInitInstrs numBlocks inSets maxReg blkIdx rest cur
      | .jump target =>
        decide (target < numBlocks) && regSetSubset maxReg (inSets target) cur
      | .ret _ =>
        true

/-- Executable definite-initialization verifier for one basic block `blk`. -/
def checkDefInitBlock
    (numBlocks : Nat)
    (inSets : Nat -> Nat -> Bool)
    (maxReg : Nat)
    (blkIdx : Nat)
    (blk : DefInitBlock)
    (entrySet : Nat -> Bool) : Bool :=
  checkDefInitInstrs numBlocks inSets maxReg blkIdx blk.instrs entrySet

/-- Verifies a pre-computed `inSets` fixed point over all blocks `0 .. blocks.length - 1`. -/
def checkDefInitPost
    (blocks : List DefInitBlock)
    (entryLive : Nat -> Bool)
    (inSets : Nat -> Nat -> Bool)
    (maxReg : Nat) : Bool :=
  decide (0 < blocks.length) &&
    regSetSubset maxReg (inSets 0) entryLive &&
    forallLt blocks.length (fun b =>
      match blocks[b]? with
      | some blk => checkDefInitBlock blocks.length inSets maxReg b blk (inSets b)
      | none => false)

/-- Single forward abstract transfer over one block to refine successor `inSets`. -/
private def transferInstrsOut
    (maxReg : Nat)
    (blkIdx : Nat)
    (insList : List DefInitInstr)
    (cur : Nat -> Bool)
    (acc : Nat -> Nat -> Bool) : Nat -> Nat -> Bool :=
  match insList with
  | [] =>
    fun b r => if b == blkIdx + 1 then acc b r && cur r else acc b r
  | ins :: rest =>
    match ins with
    | .noop | .op _ none =>
      transferInstrsOut maxReg blkIdx rest cur acc
    | .op _ (some d) =>
      let cur' := fun r => cur r || decide (r = d)
      transferInstrsOut maxReg blkIdx rest cur' acc
    | .branchIf _ target =>
      let acc' := fun b r => if b == target then acc b r && cur r else acc b r
      transferInstrsOut maxReg blkIdx rest cur acc'
    | .jump target =>
      fun b r => if b == target then acc b r && cur r else acc b r
    | .ret _ => acc

private def refineAllBlocks
    (blocks : List DefInitBlock)
    (entryLive : Nat -> Bool)
    (maxReg : Nat)
    (inSets : Nat -> Nat -> Bool) : Nat -> (Nat -> Nat -> Bool) -> (Nat -> Nat -> Bool)
  | 0, cur => cur
  | n + 1, cur =>
    let cur' :=
      match blocks[n]? with
      | some blk => transferInstrsOut maxReg n blk.instrs (inSets n) cur
      | none => cur
    let refined := refineAllBlocks blocks entryLive maxReg inSets n cur'
    fun b r => if b == 0 then entryLive r && refined 0 r else refined b r

private def iterateDefInit
    (blocks : List DefInitBlock)
    (entryLive : Nat -> Bool)
    (maxReg : Nat) : Nat -> (Nat -> Nat -> Bool) -> (Nat -> Nat -> Bool)
  | 0, cur => cur
  | fuel + 1, cur =>
    iterateDefInit blocks entryLive maxReg fuel
      (refineAllBlocks blocks entryLive maxReg cur blocks.length cur)

/-- Computes the greatest-fixed-point must-definite-initialization sets over
    `blocks` starting from `entryLive` at block `0`, then verifies `checkDefInitPost`. -/
def computeDefInitInSets
    (blocks : List DefInitBlock)
    (entryLive : Nat -> Bool)
    (maxReg : Nat) : Nat -> Nat -> Bool :=
  let init : Nat -> Nat -> Bool := fun b r =>
    if b == 0 then decide (r < maxReg) && entryLive r else decide (r < maxReg)
  let fuel := (blocks.length + 1) * (maxReg + 1)
  iterateDefInit blocks entryLive maxReg fuel init

/-- Executable CFG definite-initialization checker mirroring `zero-tcb::verify_def_init`. -/
def checkDefInitCfg
    (blocks : List DefInitBlock)
    (entryLive : Nat -> Bool)
    (maxReg : Nat) : Bool :=
  checkDefInitPost blocks entryLive (computeDefInitInSets blocks entryLive maxReg) maxReg

/-- Concrete partial physical register file (`none` denotes an uninitialized slot). -/
abbrev PartialRegFile := Nat -> Option Int

/-- Concrete machine CFG execution state. -/
inductive CfgExecState where
  | running (blkIdx : Nat) (pc : Nat) (rf : PartialRegFile)
  | halted
  | faultUninitReg (reg : Nat)
  | faultBadTarget

/-- Returns `true` iff every physical register in `regs` is initialized in `rf`. -/
def allRegsDefined (rf : PartialRegFile) (regs : List Nat) : Bool :=
  regs.all (fun r => (rf r).isSome)

/-- Single concrete operational machine step over `blocks`. -/
def stepCfg
    (blocks : List DefInitBlock)
    (evalCond : PartialRegFile -> Nat -> Bool)
    (evalOp : PartialRegFile -> DefInitInstr -> Int) :
    CfgExecState -> CfgExecState
  | .halted => .halted
  | .faultUninitReg r => .faultUninitReg r
  | .faultBadTarget => .faultBadTarget
  | .running blkIdx pc rf =>
    match blocks[blkIdx]? with
    | none => .faultBadTarget
    | some blk =>
      match blk.instrs[pc]? with
      | none =>
        if blkIdx + 1 < blocks.length then
          .running (blkIdx + 1) 0 rf
        else
          .faultBadTarget
      | some ins =>
        if !allRegsDefined rf (defInitSrcs ins) then
          match (defInitSrcs ins).find? (fun r => !(rf r).isSome) with
          | some bad => .faultUninitReg bad
          | none => .faultUninitReg 0
        else
          match ins with
          | .noop => .running blkIdx (pc + 1) rf
          | .op _ none => .running blkIdx (pc + 1) rf
          | .op _ (some d) =>
            let v := evalOp rf ins
            let rf' : PartialRegFile := fun r => if r == d then some v else rf r
            .running blkIdx (pc + 1) rf'
          | .branchIf cond target =>
            if evalCond rf cond then
              .running target 0 rf
            else
              .running blkIdx (pc + 1) rf
          | .jump target => .running target 0 rf
          | .ret _ => .halted

/-- Multi-step concrete CFG execution for `steps` steps. -/
def execCfgN
    (blocks : List DefInitBlock)
    (evalCond : PartialRegFile -> Nat -> Bool)
    (evalOp : PartialRegFile -> DefInitInstr -> Int) :
    Nat -> CfgExecState -> CfgExecState
  | 0, st => st
  | n + 1, st => execCfgN blocks evalCond evalOp n (stepCfg blocks evalCond evalOp st)

private theorem drop_at_succ {A : Type} :
    forall (l : List A) (pc : Nat) (x : A),
      l[pc]? = some x -> l.drop pc = x :: l.drop (pc + 1)
  | [], _, _, h => by cases h
  | _ :: _, 0, _, h => by
    simp at h
    subst h
    rfl
  | _ :: t, pc + 1, x, h => by
    simpa using drop_at_succ t pc x h

private theorem getElem?_none_len_le {A : Type} :
    forall (l : List A) (pc : Nat),
      l[pc]? = none -> l.length <= pc
  | [], _, _ => Nat.zero_le _
  | _ :: _, 0, h => by simp at h
  | _ :: t, pc + 1, h => Nat.succ_le_succ (getElem?_none_len_le t pc h)

private theorem list_drop_of_len_le {A : Type} :
    forall (l : List A) (pc : Nat), l.length <= pc -> l.drop pc = []
  | [], _, _ => by simp
  | _ :: t, 0, h => by simp at h
  | _ :: t, pc + 1, h => by
    have h' : t.length <= pc := Nat.le_of_succ_le_succ h
    simpa using list_drop_of_len_le t pc h'

/-- Inductive CFG execution invariant connecting `checkDefInitPost` to `PartialRegFile`. -/
def CfgStateSafe
    (blocks : List DefInitBlock)
    (inSets : Nat -> Nat -> Bool)
    (maxReg : Nat) : CfgExecState -> Prop
  | .halted => True
  | .faultUninitReg _ => False
  | .faultBadTarget => False
  | .running blkIdx pc rf =>
    exists (blk : DefInitBlock) (cur : Nat -> Bool),
      blocks[blkIdx]? = some blk /\
      (forall r, r < maxReg -> cur r = true -> (rf r).isSome = true) /\
      checkDefInitInstrs blocks.length inSets maxReg blkIdx (blk.instrs.drop pc) cur = true

private theorem allRegsDefined_of_cur
    (rf : PartialRegFile) (cur : Nat -> Bool) (maxReg : Nat)
    (hrf : forall r, r < maxReg -> cur r = true -> (rf r).isSome = true) :
    forall srcs : List Nat,
      srcs.all (fun s => decide (s < maxReg) && cur s) = true ->
      allRegsDefined rf srcs = true := by
  intro srcs hsrcs
  unfold allRegsDefined
  rw [List.all_eq_true] at hsrcs |-
  intro s hs
  have hmem := hsrcs s hs
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hmem
  exact hrf s hmem.1 hmem.2

private theorem stepCfg_preserves_safe
    (blocks : List DefInitBlock)
    (entryLive : Nat -> Bool)
    (inSets : Nat -> Nat -> Bool)
    (maxReg : Nat)
    (evalCond : PartialRegFile -> Nat -> Bool)
    (evalOp : PartialRegFile -> DefInitInstr -> Int)
    (hpost : checkDefInitPost blocks entryLive inSets maxReg = true)
    (st : CfgExecState)
    (hsafe : CfgStateSafe blocks inSets maxReg st) :
    CfgStateSafe blocks inSets maxReg (stepCfg blocks evalCond evalOp st) := by
  unfold checkDefInitPost at hpost
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hpost
  have _hlen_pos := hpost.1.1
  have _h0 := hpost.1.2
  have hblks := hpost.2
  have hblk_chk :
      forall b, b < blocks.length ->
        exists blk, blocks[b]? = some blk /\
          checkDefInitInstrs blocks.length inSets maxReg b blk.instrs (inSets b) = true := by
    intro b hb
    have hmatch := (forallLt_spec blocks.length _).mp hblks b hb
    cases hget : blocks[b]? with
    | none => simp [hget] at hmatch
    | some blk =>
      simp [hget, checkDefInitBlock] at hmatch
      exact Exists.intro blk (And.intro rfl hmatch)
  cases st with
  | halted => exact trivial
  | faultUninitReg _ => exact False.elim hsafe
  | faultBadTarget => exact False.elim hsafe
  | running blkIdx pc rf =>
    cases hsafe with | intro blk hsafe1 =>
    cases hsafe1 with | intro cur hsafe2 =>
    have hblk := hsafe2.1
    have hrf := hsafe2.2.1
    have hdrop := hsafe2.2.2
    unfold stepCfg
    dsimp only
    rw [hblk]
    dsimp only
    cases hpc : blk.instrs[pc]? with
    | none =>
      dsimp only
      have hlen_le := getElem?_none_len_le blk.instrs pc hpc
      have hnil := list_drop_of_len_le blk.instrs pc hlen_le
      rw [hnil] at hdrop
      unfold checkDefInitInstrs at hdrop
      simp only [Bool.and_eq_true, decide_eq_true_eq] at hdrop
      have hnext_lt := hdrop.1
      have hsub := hdrop.2
      simp only [hnext_lt, reduceIte]
      cases hblk_chk (blkIdx + 1) hnext_lt with | intro nextBlk hnext_p =>
      have hnext_get := hnext_p.1
      have hnext_chk := hnext_p.2
      refine Exists.intro nextBlk (Exists.intro (inSets (blkIdx + 1)) (And.intro hnext_get (And.intro ?_ ?_)))
      . intro r hr hin
        exact hrf r hr (regSetSubset_spec maxReg (inSets (blkIdx + 1)) cur hsub r hr hin)
      . simpa using hnext_chk
    | some ins =>
      dsimp only
      have hcons := drop_at_succ blk.instrs pc ins hpc
      rw [hcons] at hdrop
      unfold checkDefInitInstrs at hdrop
      dsimp only at hdrop
      cases hsrcs : (defInitSrcs ins).all (fun s => decide (s < maxReg) && cur s) with
      | false =>
        simp [hsrcs] at hdrop
      | true =>
        have hdef := allRegsDefined_of_cur rf cur maxReg hrf (defInitSrcs ins) hsrcs
        simp only [hsrcs, Bool.not_true, Bool.false_eq_true, reduceIte] at hdrop
        simp only [hdef, Bool.not_true, Bool.false_eq_true, reduceIte]
        cases ins with
        | noop =>
          exact Exists.intro blk (Exists.intro cur (And.intro hblk (And.intro hrf hdrop)))
        | op srcs dst =>
          cases dst with
          | none =>
            exact Exists.intro blk (Exists.intro cur (And.intro hblk (And.intro hrf hdrop)))
          | some d =>
            refine Exists.intro blk (Exists.intro (fun r => cur r || decide (r = d)) (And.intro hblk (And.intro ?_ hdrop)))
            intro r hr hcur'
            simp only [Bool.or_eq_true, decide_eq_true_eq] at hcur'
            by_cases hrd : r = d
            . subst hrd
              simp
            . have hcur_r : cur r = true := by
                rcases hcur' with hc | hc
                . exact hc
                . exact False.elim (hrd hc)
              have hbeq : (r == d) = false := beq_false_of_ne hrd
              simp only [hbeq, Bool.false_eq_true, reduceIte]
              exact hrf r hr hcur_r
        | branchIf cond target =>
          simp only [Bool.and_eq_true, decide_eq_true_eq] at hdrop
          have htgt_lt := hdrop.1.1
          have hsub := hdrop.1.2
          have hrest := hdrop.2
          by_cases hcond : evalCond rf cond = true
          . simp only [hcond, reduceIte]
            cases hblk_chk target htgt_lt with | intro tgtBlk htgt_p =>
            have htgt_get := htgt_p.1
            have htgt_chk := htgt_p.2
            refine Exists.intro tgtBlk (Exists.intro (inSets target) (And.intro htgt_get (And.intro ?_ ?_)))
            . intro r hr hin
              exact hrf r hr (regSetSubset_spec maxReg (inSets target) cur hsub r hr hin)
            . simpa using htgt_chk
          . have hcf : evalCond rf cond = false := Bool.eq_false_iff.mpr hcond
            simp only [hcf, Bool.false_eq_true, reduceIte]
            exact Exists.intro blk (Exists.intro cur (And.intro hblk (And.intro hrf hrest)))
        | jump target =>
          simp only [Bool.and_eq_true, decide_eq_true_eq] at hdrop
          have htgt_lt := hdrop.1
          have hsub := hdrop.2
          cases hblk_chk target htgt_lt with | intro tgtBlk htgt_p =>
          have htgt_get := htgt_p.1
          have htgt_chk := htgt_p.2
          refine Exists.intro tgtBlk (Exists.intro (inSets target) (And.intro htgt_get (And.intro ?_ ?_)))
          . intro r hr hin
            exact hrf r hr (regSetSubset_spec maxReg (inSets target) cur hsub r hr hin)
          . simpa using htgt_chk
        | ret vals =>
          exact trivial

private theorem execCfgN_preserves_safe
    (blocks : List DefInitBlock)
    (entryLive : Nat -> Bool)
    (inSets : Nat -> Nat -> Bool)
    (maxReg : Nat)
    (evalCond : PartialRegFile -> Nat -> Bool)
    (evalOp : PartialRegFile -> DefInitInstr -> Int)
    (hpost : checkDefInitPost blocks entryLive inSets maxReg = true) :
    forall (steps : Nat) (st : CfgExecState),
      CfgStateSafe blocks inSets maxReg st ->
      CfgStateSafe blocks inSets maxReg (execCfgN blocks evalCond evalOp steps st)
  | 0, _, h => h
  | n + 1, st, h =>
    execCfgN_preserves_safe blocks entryLive inSets maxReg evalCond evalOp hpost n
      (stepCfg blocks evalCond evalOp st)
      (stepCfg_preserves_safe blocks entryLive inSets maxReg evalCond evalOp hpost st h)

/-- Theorem #13 (`def_init_no_ghost_reg`):
    Whenever `checkDefInitCfg blocks entryLive maxReg = true` and the initial
    partial register file `rf0` initializes every entry-live register `< maxReg`,
    then for EVERY execution step count `steps : Nat`, concrete execution from
    block `0` never reads an uninitialized physical register (`faultUninitReg`)
    and never branches outside the CFG (`faultBadTarget`). -/
theorem def_init_no_ghost_reg
    (blocks : List DefInitBlock)
    (entryLive : Nat -> Bool)
    (maxReg : Nat)
    (rf0 : PartialRegFile)
    (evalCond : PartialRegFile -> Nat -> Bool)
    (evalOp : PartialRegFile -> DefInitInstr -> Int)
    (hinit : forall r, r < maxReg -> entryLive r = true -> (rf0 r).isSome = true)
    (hchk : checkDefInitCfg blocks entryLive maxReg = true)
    (steps : Nat) :
    (forall badReg : Nat,
      Ne (execCfgN blocks evalCond evalOp steps (.running 0 0 rf0)) (.faultUninitReg badReg)) /\
      Ne (execCfgN blocks evalCond evalOp steps (.running 0 0 rf0)) .faultBadTarget := by
  unfold checkDefInitCfg at hchk
  let inSets := computeDefInitInSets blocks entryLive maxReg
  have hpost_copy := hchk
  unfold checkDefInitPost at hpost_copy
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hpost_copy
  have hlen_pos := hpost_copy.1.1
  have hsub0 := hpost_copy.1.2
  have hblks := hpost_copy.2
  have h0_match := (forallLt_spec blocks.length _).mp hblks 0 hlen_pos
  have h_safe0 : CfgStateSafe blocks inSets maxReg (.running 0 0 rf0) := by
    cases hget0 : blocks[0]? with
    | none => simp [hget0] at h0_match
    | some blk0 =>
      simp [hget0, checkDefInitBlock] at h0_match
      refine Exists.intro blk0 (Exists.intro (inSets 0) (And.intro hget0 (And.intro ?_ ?_)))
      . intro r hr hin0
        exact hinit r hr (regSetSubset_spec maxReg (inSets 0) entryLive hsub0 r hr hin0)
      . simpa using h0_match
  have h_final :=
    execCfgN_preserves_safe blocks entryLive inSets maxReg evalCond evalOp hchk steps
      (.running 0 0 rf0) h_safe0
  refine And.intro ?_ ?_
  . intro badReg heq
    rw [heq] at h_final
    exact h_final
  . intro heq
    rw [heq] at h_final
    exact h_final

/-- Counterexample lemma: reading an uninitialized register `r` (such as a
    ghost-register `TrapIf(r8)` comparing `r8` before defining `r8`) at entry
    block `0` when `entryLive r = false` causes `checkDefInitCfg` to reject. -/
theorem uninit_ghost_reg_rejected
    (r maxReg : Nat)
    (rest : List DefInitInstr)
    (tailBlocks : List DefInitBlock)
    (entryLive : Nat -> Bool)
    (h_uninit : entryLive r = false) :
    checkDefInitCfg
      ({ instrs := .op [r] (some r) :: rest } :: tailBlocks)
      entryLive
      maxReg = false := by
  unfold checkDefInitCfg
  cases h :
      checkDefInitPost
        ({ instrs := .op [r] (some r) :: rest } :: tailBlocks)
        entryLive
        (computeDefInitInSets
          ({ instrs := .op [r] (some r) :: rest } :: tailBlocks)
          entryLive maxReg)
        maxReg with
  | false => rfl
  | true =>
    exfalso
    let blks : List DefInitBlock := { instrs := .op [r] (some r) :: rest } :: tailBlocks
    let inSets : Nat -> Nat -> Bool := computeDefInitInSets blks entryLive maxReg
    have hcopy : checkDefInitPost blks entryLive inSets maxReg = true := h
    unfold checkDefInitPost at hcopy
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hcopy
    have hlen_pos := hcopy.1.1
    have hsub0 := hcopy.1.2
    have hblks := hcopy.2
    have h0 := (forallLt_spec blks.length _).mp hblks 0 hlen_pos
    have hget0 : blks[0]? = some { instrs := .op [r] (some r) :: rest } := rfl
    rw [hget0] at h0
    dsimp only [checkDefInitBlock] at h0
    unfold checkDefInitInstrs at h0
    dsimp only at h0
    cases hsrcs : (decide (r < maxReg) && inSets 0 r) with
    | false =>
      have hsrcs' : (defInitSrcs (.op [r] (some r))).all (fun s => decide (s < maxReg) && inSets 0 s) = false := by
        simpa [defInitSrcs] using hsrcs
      simp [hsrcs'] at h0
    | true =>
      simp only [Bool.and_eq_true, decide_eq_true_eq] at hsrcs
      have hentry_r := regSetSubset_spec maxReg (inSets 0) entryLive hsub0 r hsrcs.1 hsrcs.2
      rw [h_uninit] at hentry_r
      cases hentry_r

-- ============================================================================
-- 7. Cold-Path Stack Spill Verification (`ColdPathSpill`)
-- ============================================================================

/-- Cold-path stack spill slot assignment for one SSA value. -/
structure SpillSlotAssign where
  range : LiveRange
  slot : Nat
  inHotLoop : Bool
  deriving DecidableEq, Repr

/-- Pairwise stack-slot interference check mirroring `zero-tcb::check_reg_map`. -/
def checkSpillPairDisjoint (a b : SpillSlotAssign) : Bool :=
  if a.range.nodeId == b.range.nodeId then
    true
  else if a.slot != b.slot then
    true
  else
    !(decide (a.range.defPos < b.range.lastUsePos) &&
      decide (b.range.defPos < a.range.lastUsePos))

/-- Executable cold-spill frame verifier enforcing:
    - `hotSpills == 0` and no assignment inside a `ThetaBody` (`!inHotLoop`),
    - SysV 16-byte stack frame alignment (`frameBytes % 16 == 0`),
    - Bounds (`slot * 8 + 8 <= frameBytes`), and
    - Non-aliasing across overlapping live ranges. -/
def checkSpillFrame (spills : List SpillSlotAssign) (frameBytes hotSpills : Nat) : Bool :=
  decide (hotSpills = 0) &&
    decide (frameBytes % 16 = 0) &&
    spills.all (fun s => !s.inHotLoop && decide (s.slot * 8 + 8 <= frameBytes)) &&
    spills.all (fun a => spills.all (fun b => checkSpillPairDisjoint a b))

/-- No two distinct simultaneously-live spilled values share the same stack slot. -/
def NoSpillAliasing (spills : List SpillSlotAssign) : Prop :=
  forall a, Membership.mem spills a -> forall b, Membership.mem spills b -> forall pos : Nat,
    Not (a.range.nodeId = b.range.nodeId) ->
    liveAt a.range pos ->
    liveAt b.range pos ->
    Not (a.slot = b.slot)

/-- Full validity invariant for cold-path stack spills. -/
def SpillFrameValid (spills : List SpillSlotAssign) (frameBytes hotSpills : Nat) : Prop :=
  hotSpills = 0 /\
  frameBytes % 16 = 0 /\
  (forall s, Membership.mem spills s -> s.inHotLoop = false /\ s.slot * 8 + 8 <= frameBytes) /\
  NoSpillAliasing spills

/-- Concrete stack-frame memory paired with per-slot def-before-use initialization bits. -/
structure StackFrameMem where
  mem : Nat -> Int
  defined : Nat -> Bool

/-- Concrete `SpillStore` semantics: writes `val` to `slot` and marks `slot` initialized. -/
def spillStoreSlot (st : StackFrameMem) (slot : Nat) (val : Int) : StackFrameMem :=
  { mem := fun k => if k == slot then val else st.mem k
    defined := fun k => if k == slot then true else st.defined k }

/-- Concrete `SpillLoad` semantics: requires in-bounds `slot * 8 + 8 <= frameBytes`
    and prior initialization (`defined slot = true`), failing closed to `none` otherwise. -/
def spillLoadSlot (st : StackFrameMem) (slot frameBytes : Nat) : Option Int :=
  if decide (slot * 8 + 8 <= frameBytes) && st.defined slot then
    some (st.mem slot)
  else
    none

theorem check_spill_frame_sound
    (spills : List SpillSlotAssign) (frameBytes hotSpills : Nat)
    (hchk : checkSpillFrame spills frameBytes hotSpills = true) :
    SpillFrameValid spills frameBytes hotSpills := by
  unfold checkSpillFrame at hchk
  simp only [Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq, Bool.not_eq_true'] at hchk
  have hhot := hchk.1.1.1
  have halign := hchk.1.1.2
  have hinb := hchk.1.2
  have hdisj := hchk.2
  refine And.intro hhot (And.intro halign (And.intro (fun s hs => ?_) ?_))
  . exact hinb s hs
  . intro a ha b hb pos hne hla hlb hslot
    have hp := hdisj a ha b hb
    unfold checkSpillPairDisjoint at hp
    have hne_b : (a.range.nodeId == b.range.nodeId) = false := beq_false_of_ne hne
    have hslot_b : (a.slot != b.slot) = false := by simp [hslot]
    rw [hne_b, hslot_b] at hp
    simp only [Bool.false_eq_true, reduceIte, Bool.not_eq_true',
      Bool.and_eq_false_iff, decide_eq_false_iff_not] at hp
    unfold liveAt at hla hlb
    omega

/-- Soundness of cold-path stack spill frames (`ColdPathSpill`):
    passing `checkSpillFrame` guarantees `hot_spills == 0`, 16-byte alignment,
    in-bounds cold-only slots, zero aliasing across live ranges, non-interference
    of `SpillStore`, and exact def-before-use reload semantics. -/
theorem cold_spill_slot_sound
    (spills : List SpillSlotAssign) (frameBytes hotSpills : Nat)
    (st : StackFrameMem) (a b : SpillSlotAssign) (pos : Nat) (val : Int)
    (hchk : checkSpillFrame spills frameBytes hotSpills = true)
    (ha : Membership.mem spills a) (hb : Membership.mem spills b)
    (hne : Not (a.range.nodeId = b.range.nodeId))
    (hla : liveAt a.range pos) (hlb : liveAt b.range pos) :
    SpillFrameValid spills frameBytes hotSpills /\
    (spillStoreSlot st a.slot val).mem b.slot = st.mem b.slot /\
    (spillStoreSlot st a.slot val).defined b.slot = st.defined b.slot /\
    spillLoadSlot (spillStoreSlot st a.slot val) a.slot frameBytes = some val := by
  have hval := check_spill_frame_sound spills frameBytes hotSpills hchk
  have hhot := hval.1
  have halign := hval.2.1
  have hinb := hval.2.2.1
  have hnoalias := hval.2.2.2
  have hslot_ne : Not (a.slot = b.slot) := hnoalias a ha b hb pos hne hla hlb
  have hbound_a : a.slot * 8 + 8 <= frameBytes := (hinb a ha).2
  refine And.intro (And.intro hhot (And.intro halign (And.intro hinb hnoalias))) (And.intro ?_ (And.intro ?_ ?_))
  . simp [spillStoreSlot, Ne.symm hslot_ne]
  . simp [spillStoreSlot, Ne.symm hslot_ne]
  . simp [spillLoadSlot, spillStoreSlot, hbound_a]

/-- Counterexample lemma: overlapping live values assigned to the same stack slot
    fail closed (`checkSpillFrame = false`). -/
theorem cold_spill_aliasing_rejected
    (spills : List SpillSlotAssign) (frameBytes hotSpills : Nat)
    (a b : SpillSlotAssign) (pos : Nat)
    (ha : Membership.mem spills a) (hb : Membership.mem spills b)
    (hne : Not (a.range.nodeId = b.range.nodeId))
    (hslot : a.slot = b.slot)
    (hla : liveAt a.range pos) (hlb : liveAt b.range pos) :
    checkSpillFrame spills frameBytes hotSpills = false := by
  cases h : checkSpillFrame spills frameBytes hotSpills with
  | false => rfl
  | true =>
    exfalso
    have hnoalias := (check_spill_frame_sound spills frameBytes hotSpills h).2.2.2
    exact hnoalias a ha b hb pos hne hla hlb hslot

/-- Counterexample lemma: out-of-bounds slots, unaligned frames (`frameBytes % 16 != 0`),
    or hot-loop spills (`hotSpills != 0` or `inHotLoop = true`) fail closed. -/
theorem cold_spill_oob_rejected
    (spills : List SpillSlotAssign) (frameBytes hotSpills : Nat)
    (h_bad : Not (hotSpills = 0) \/ Not (frameBytes % 16 = 0) \/
      (exists s, Membership.mem spills s /\ (s.inHotLoop = true \/ Not (s.slot * 8 + 8 <= frameBytes)))) :
    checkSpillFrame spills frameBytes hotSpills = false := by
  cases h : checkSpillFrame spills frameBytes hotSpills with
  | false => rfl
  | true =>
    exfalso
    have h_chk_sp := check_spill_frame_sound spills frameBytes hotSpills h
    have hhot := h_chk_sp.1
    have halign := h_chk_sp.2.1
    have hinb := h_chk_sp.2.2.1
    cases h_bad with
    | inl h1 => exact h1 hhot
    | inr h23 =>
      cases h23 with
      | inl h2 => exact h2 halign
      | inr hex =>
        cases hex with | intro s hs3 =>
        have hs := hs3.1
        have h3 := hs3.2
        cases h3 with
        | inl h_loop =>
          have hcold := (hinb s hs).1
          rw [h_loop] at hcold
          cases hcold
        | inr h_oob => exact h_oob (hinb s hs).2

-- ============================================================================
-- 8. System V AMD64 `StackArgLoad` vs `SpillLoad` Disjointness
-- ============================================================================

/-- Byte offset of System V AMD64 stack argument `argIdx >= 6` relative to `rbp`,
    accounting for saved `rbp` (`8` bytes) and return address (`8` bytes). -/
def stackArgRbpOffset (argIdx : Nat) : Nat :=
  16 + 8 * (argIdx - 6)

/-- Under a frame-pointer prologue (`push rbp; mov rbp, rsp; ...; sub rsp, frameBytes`),
    every local spill slot `[rsp + slot * 8, rsp + slot * 8 + 8)` lies strictly below
    `rbp`, while every `StackArgLoad` (`argIdx >= 6`) lies strictly at or above
    `rbp + 16`, guaranteeing zero address aliasing between `SpillLoad` and `StackArgLoad`. -/
theorem stack_arg_load_disjoint_from_spill
    (rsp rbp frameBytes slot argIdx : Nat)
    (hframe : rsp + frameBytes <= rbp)
    (hslot : slot * 8 + 8 <= frameBytes)
    (harg : 6 <= argIdx) :
    rsp + slot * 8 + 8 <= rbp /\
    rbp + 16 <= rbp + stackArgRbpOffset argIdx /\
    rsp + slot * 8 + 8 <= rbp + stackArgRbpOffset argIdx := by
  have _ := harg
  unfold stackArgRbpOffset
  omega

-- ============================================================================
-- 9. VEX2/VEX3/EVEX Opcode & Register Discrimination (`vex_opcode_check_sound`)
-- ============================================================================

/-- x86-64 vector encoding prefix family (`0xC5` VEX2, `0xC4` VEX3, `0x62` EVEX). -/
inductive VexPrefixKind where
  | vex2
  | vex3
  | evex
  deriving DecidableEq, Repr

/-- Decoded VEX2/VEX3/EVEX instruction fields matching `check_x86_64_insn`. -/
structure VexEncoding where
  prefixKind : VexPrefixKind
  map : Nat
  pp : Nat
  w : Bool
  opc : Nat
  reg : Nat
  vvvv : Nat
  rm : Nat
  byteLen : Nat
  deriving DecidableEq, Repr

/-- Machine-level vector operation descriptor against which VEX bytes are checked. -/
inductive VexMachineOp where
  | vpaddd (dst src1 src2 : Nat)
  | vpsubd (dst src1 src2 : Nat)
  | vfmadd231ps (dst src1 src2 : Nat)
  | vfnmadd231ps (dst src1 src2 : Nat)
  | vbroadcastss (dst src : Nat)
  | vpxor (dst src1 src2 : Nat)
  | vmovupsLoad (dst src : Nat)
  | vmovdquLoad (dst src : Nat)
  deriving DecidableEq, Repr

/-- Canonical `(map, pp, w, opc, reg, vvvv, rm)` specification for a `VexMachineOp`. -/
structure VexOpSpec where
  reqMap : Nat
  reqPp : Nat
  reqW : Option Bool
  reqOpc : Nat
  reqReg : Nat
  reqVvvv : Option Nat
  reqRm : Nat
  deriving DecidableEq, Repr

/-- Maps each `VexMachineOp` to its exact x86-64 VEX/EVEX field requirements:
    - `vpaddd`:       map=1 (`0F`),   pp=1 (`66`), opc=`0xFE`, dst=reg, src1=vvvv, src2=rm
    - `vpsubd`:       map=1 (`0F`),   pp=1 (`66`), opc=`0xFA`, dst=reg, src1=vvvv, src2=rm
    - `vfmadd231ps`:  map=2 (`0F38`), pp=1 (`66`), W=0, opc=`0xB8`, dst=reg, src1=vvvv, src2=rm
    - `vfnmadd231ps`: map=2 (`0F38`), pp=1 (`66`), W=0, opc=`0xBC`, dst=reg, src1=vvvv, src2=rm
    - `vbroadcastss`: map=2 (`0F38`), pp=1 (`66`), W=0, opc=`0x18`, dst=reg, vvvv=0, src=rm
    - `vpxor`:        map=1 (`0F`),   pp=1 (`66`), opc=`0xEF`, dst=reg, src1=vvvv, src2=rm
    - `vmovupsLoad`:  map=1 (`0F`),   pp=0 (`none`), opc=`0x10`, dst=reg, vvvv=0, src=rm
    - `vmovdquLoad`:  map=1 (`0F`),   pp=2 (`F3`), opc=`0x6F`, dst=reg, vvvv=0, src=rm -/
def expectedVexSpec : VexMachineOp -> VexOpSpec
  | .vpaddd dst src1 src2 =>
    { reqMap := 1, reqPp := 1, reqW := none, reqOpc := 0xFE,
      reqReg := dst, reqVvvv := some src1, reqRm := src2 }
  | .vpsubd dst src1 src2 =>
    { reqMap := 1, reqPp := 1, reqW := none, reqOpc := 0xFA,
      reqReg := dst, reqVvvv := some src1, reqRm := src2 }
  | .vfmadd231ps dst src1 src2 =>
    { reqMap := 2, reqPp := 1, reqW := some false, reqOpc := 0xB8,
      reqReg := dst, reqVvvv := some src1, reqRm := src2 }
  | .vfnmadd231ps dst src1 src2 =>
    { reqMap := 2, reqPp := 1, reqW := some false, reqOpc := 0xBC,
      reqReg := dst, reqVvvv := some src1, reqRm := src2 }
  | .vbroadcastss dst src =>
    { reqMap := 2, reqPp := 1, reqW := some false, reqOpc := 0x18,
      reqReg := dst, reqVvvv := some 0, reqRm := src }
  | .vpxor dst src1 src2 =>
    { reqMap := 1, reqPp := 1, reqW := none, reqOpc := 0xEF,
      reqReg := dst, reqVvvv := some src1, reqRm := src2 }
  | .vmovupsLoad dst src =>
    { reqMap := 1, reqPp := 0, reqW := none, reqOpc := 0x10,
      reqReg := dst, reqVvvv := some 0, reqRm := src }
  | .vmovdquLoad dst src =>
    { reqMap := 1, reqPp := 2, reqW := none, reqOpc := 0x6F,
      reqReg := dst, reqVvvv := some 0, reqRm := src }

/-- Structural validity of VEX2/VEX3/EVEX prefix header fields. -/
def validVexHeader (enc : VexEncoding) : Bool :=
  match enc.prefixKind with
  | .vex2 => decide (enc.map = 1) && decide (enc.w = false)
  | .vex3 => decide (enc.map = 1 || enc.map = 2 || enc.map = 3)
  | .evex => decide (enc.map = 1 || enc.map = 2 || enc.map = 3)

/-- Executable VEX2/VEX3/EVEX verifier validating prefix header, length,
    `(map, pp, w, opc)`, and register fields `(reg, vvvv, rm)`. -/
def checkVexInsn (op : VexMachineOp) (expectedLen : Nat) (enc : VexEncoding) : Bool :=
  let spec := expectedVexSpec op
  let wOk := match spec.reqW with
    | some w => decide (enc.w = w)
    | none => true
  let vvvvOk := match spec.reqVvvv with
    | some v => decide (enc.vvvv = v)
    | none => true
  validVexHeader enc &&
    decide (enc.byteLen = expectedLen) &&
    decide (enc.map = spec.reqMap) &&
    decide (enc.pp = spec.reqPp) &&
    wOk &&
    decide (enc.opc = spec.reqOpc) &&
    decide (enc.reg = spec.reqReg) &&
    vvvvOk &&
    decide (enc.rm = spec.reqRm)

/-- Group-level `SimdFma` verifier requiring every instruction to pass
    `checkVexInsn` AND at least one instruction to carry primary FMA opcode
    `0xB8` (`vfmadd231ps` under `map=2, pp=1, w=false`) rather than helper
    `0x18` (`vbroadcastss`) or `0x10` (`vmovups`). -/
def checkSimdFmaGroup (insns : List (Prod VexMachineOp (Prod Nat VexEncoding))) : Bool :=
  insns.all (fun entry => checkVexInsn entry.1 entry.2.1 entry.2.2) &&
    insns.any (fun entry =>
      decide (entry.2.2.map = 2) &&
        decide (entry.2.2.pp = 1) &&
        decide (entry.2.2.w = false) &&
        decide (entry.2.2.opc = 0xB8))

/-- Concrete specification predicate equating decoded `VexEncoding` fields to
    `expectedVexSpec op` and `expectedLen`. -/
def VexEncodingMatchesSpec (op : VexMachineOp) (expectedLen : Nat) (enc : VexEncoding) : Prop :=
  let spec := expectedVexSpec op
  validVexHeader enc = true /\
    enc.byteLen = expectedLen /\
    enc.map = spec.reqMap /\
    enc.pp = spec.reqPp /\
    (forall w, spec.reqW = some w -> enc.w = w) /\
    enc.opc = spec.reqOpc /\
    enc.reg = spec.reqReg /\
    (forall v, spec.reqVvvv = some v -> enc.vvvv = v) /\
    enc.rm = spec.reqRm

/-- Soundness and completeness of `checkVexInsn` + `checkSimdFmaGroup`:
    1. Passing `checkVexInsn` implies full field-by-field conformance
       (`VexEncodingMatchesSpec`), and any valid conforming encoding passes;
    2. If one encoding `enc` passes both `op1` and `op2`, their `VexOpSpec`
       entries (`reqMap`, `reqPp`, `reqOpc`, `reqReg`, `reqRm`) must agree;
    3. Passing `checkSimdFmaGroup` guarantees every instruction matches its
       spec AND at least one verified instruction in the group has primary
       `0xB8` (`vfmadd231ps`, `map=2, pp=1, w=false`). -/
theorem vex_opcode_check_sound :
    (forall (op : VexMachineOp) (expectedLen : Nat) (enc : VexEncoding),
      checkVexInsn op expectedLen enc = true <->
        VexEncodingMatchesSpec op expectedLen enc) /\
    (forall (op1 op2 : VexMachineOp) (len1 len2 : Nat) (enc : VexEncoding),
      checkVexInsn op1 len1 enc = true ->
      checkVexInsn op2 len2 enc = true ->
      (expectedVexSpec op1).reqMap = (expectedVexSpec op2).reqMap /\
      (expectedVexSpec op1).reqPp = (expectedVexSpec op2).reqPp /\
      (expectedVexSpec op1).reqOpc = (expectedVexSpec op2).reqOpc /\
      (expectedVexSpec op1).reqReg = (expectedVexSpec op2).reqReg /\
      (expectedVexSpec op1).reqRm = (expectedVexSpec op2).reqRm) /\
    (forall (insns : List (Prod VexMachineOp (Prod Nat VexEncoding))),
      checkSimdFmaGroup insns = true ->
      (forall entry, Membership.mem insns entry ->
        VexEncodingMatchesSpec entry.1 entry.2.1 entry.2.2) /\
      (exists entry, Membership.mem insns entry /\
        entry.2.2.map = 2 /\ entry.2.2.pp = 1 /\
        entry.2.2.w = false /\ entry.2.2.opc = 0xB8 /\
        VexEncodingMatchesSpec entry.1 entry.2.1 entry.2.2)) := by
  have h_iff :
      forall (op : VexMachineOp) (expectedLen : Nat) (enc : VexEncoding),
        checkVexInsn op expectedLen enc = true <->
          VexEncodingMatchesSpec op expectedLen enc := by
    intro op expectedLen enc
    unfold checkVexInsn VexEncodingMatchesSpec
    dsimp only
    constructor
    { intro hchk
      simp only [Bool.and_eq_true, decide_eq_true_eq] at hchk
      have h_rm := hchk.2
      have h8 := hchk.1
      have h_vvvv := h8.2
      have h7 := h8.1
      have h_reg := h7.2
      have h6 := h7.1
      have h_opc := h6.2
      have h5 := h6.1
      have h_w := h5.2
      have h4 := h5.1
      have h_pp := h4.2
      have h3 := h4.1
      have h_map := h3.2
      have h2 := h3.1
      have h_len := h2.2
      have h_hdr := h2.1
      refine And.intro h_hdr (And.intro h_len (And.intro h_map (And.intro h_pp
        (And.intro ?_ (And.intro h_opc (And.intro h_reg (And.intro ?_ h_rm)))))))
      { intro w hw
        rw [hw] at h_w
        exact decide_eq_true_eq.mp h_w }
      { intro v hv
        rw [hv] at h_vvvv
        exact decide_eq_true_eq.mp h_vvvv } }
    { intro hspec
      have h_hdr := hspec.1
      have h_len := hspec.2.1
      have h_map := hspec.2.2.1
      have h_pp := hspec.2.2.2.1
      have h_w := hspec.2.2.2.2.1
      have h_opc := hspec.2.2.2.2.2.1
      have h_reg := hspec.2.2.2.2.2.2.1
      have h_vvvv := hspec.2.2.2.2.2.2.2.1
      have h_rm := hspec.2.2.2.2.2.2.2.2
      have hw_b : (match (expectedVexSpec op).reqW with
          | some w => decide (enc.w = w)
          | none => true) = true := by
        cases h_rw : (expectedVexSpec op).reqW with
        | none => rfl
        | some w => exact decide_eq_true (h_w w h_rw)
      have hvvvv_b : (match (expectedVexSpec op).reqVvvv with
          | some v => decide (enc.vvvv = v)
          | none => true) = true := by
        cases h_rv : (expectedVexSpec op).reqVvvv with
        | none => rfl
        | some v => exact decide_eq_true (h_vvvv v h_rv)
      simp only [Bool.and_eq_true, decide_eq_true_eq]
      exact And.intro (And.intro (And.intro (And.intro (And.intro
        (And.intro (And.intro (And.intro h_hdr h_len) h_map) h_pp) hw_b) h_opc) h_reg) hvvvv_b) h_rm }
  refine And.intro h_iff (And.intro ?_ ?_)
  { intro op1 op2 len1 len2 enc h1 h2
    have m1 := (h_iff op1 len1 enc).mp h1
    have m2 := (h_iff op2 len2 enc).mp h2
    exact And.intro (m1.2.2.1.symm.trans m2.2.2.1)
      (And.intro (m1.2.2.2.1.symm.trans m2.2.2.2.1)
      (And.intro (m1.2.2.2.2.2.1.symm.trans m2.2.2.2.2.2.1)
      (And.intro (m1.2.2.2.2.2.2.1.symm.trans m2.2.2.2.2.2.2.1)
                 (m1.2.2.2.2.2.2.2.2.symm.trans m2.2.2.2.2.2.2.2.2)))) }
  { intro insns hgrp
    unfold checkSimdFmaGroup at hgrp
    simp only [Bool.and_eq_true, List.all_eq_true, List.any_eq_true, decide_eq_true_eq] at hgrp
    have hall := hgrp.1
    cases hgrp.2 with
    | intro entry hent =>
      have hmem := hent.1
      have hbits := hent.2
      have hmap := hbits.1.1.1
      have hpp := hbits.1.1.2
      have hw := hbits.1.2
      have hopc := hbits.2
      refine And.intro (fun e he => (h_iff e.1 e.2.1 e.2.2).mp (hall e he)) ?_
      exact Exists.intro entry (And.intro hmem (And.intro hmap (And.intro hpp
        (And.intro hw (And.intro hopc ((h_iff entry.1 entry.2.1 entry.2.2).mp (hall entry hmem))))))) }

/-- Counterexample theorem proving that single-byte opcode punning and
    register-field flipping are all rejected even when instruction `byteLen`
    is unchanged:
    1. `0xFE` (`vpaddd`) -> `0xFA` (`vpsubd`) at identical `byteLen` fails;
    2. `0xB8` (`vfmadd231ps`) -> `0xBC` (`vfnmadd231ps`) at identical `byteLen` fails;
    3. `0x18` (`vbroadcastss`) fails both per-op `vfmadd231ps` check AND
       group-level `checkSimdFmaGroup` when no `0xB8` opcode is present;
    4. Flipping `reg`, `vvvv`, or `rm` at identical `(map, pp, w, opc, byteLen)`
       causes `checkVexInsn` to fail closed (`false`). -/
theorem vex_opcode_punning_rejected
    (d s1 s2 expectedLen : Nat)
    (encPad encFma : VexEncoding)
    (h_pad : checkVexInsn (.vpaddd d s1 s2) expectedLen encPad = true)
    (h_fma : checkVexInsn (.vfmadd231ps d s1 s2) expectedLen encFma = true) :
    checkVexInsn (.vpaddd d s1 s2) expectedLen { encPad with opc := 0xFA } = false /\
    checkVexInsn (.vfmadd231ps d s1 s2) expectedLen { encFma with opc := 0xBC } = false /\
    checkVexInsn (.vfmadd231ps d s1 s2) expectedLen { encFma with opc := 0x18 } = false /\
    (forall (grp : List (Prod VexMachineOp (Prod Nat VexEncoding))),
      (forall e, Membership.mem grp e -> Not (e.2.2.opc = 0xB8)) ->
      checkSimdFmaGroup grp = false) /\
    (forall (r' v' m' : Nat),
      (Not (r' = encFma.reg) \/ Not (v' = encFma.vvvv) \/ Not (m' = encFma.rm)) ->
      checkVexInsn (.vfmadd231ps d s1 s2) expectedLen
        { encFma with reg := r', vvvv := v', rm := m' } = false) := by
  have m_pad := (vex_opcode_check_sound.1 (.vpaddd d s1 s2) expectedLen encPad).mp h_pad
  have m_fma := (vex_opcode_check_sound.1 (.vfmadd231ps d s1 s2) expectedLen encFma).mp h_fma
  refine And.intro ?_ (And.intro ?_ (And.intro ?_ (And.intro ?_ ?_)))
  { cases hchk : checkVexInsn (.vpaddd d s1 s2) expectedLen { encPad with opc := 0xFA } with
    | false => rfl
    | true =>
      exfalso
      have hm := (vex_opcode_check_sound.1 (.vpaddd d s1 s2) expectedLen
        { encPad with opc := 0xFA }).mp hchk
      dsimp only [VexEncodingMatchesSpec, expectedVexSpec] at hm
      omega }
  { cases hchk : checkVexInsn (.vfmadd231ps d s1 s2) expectedLen { encFma with opc := 0xBC } with
    | false => rfl
    | true =>
      exfalso
      have hm := (vex_opcode_check_sound.1 (.vfmadd231ps d s1 s2) expectedLen
        { encFma with opc := 0xBC }).mp hchk
      dsimp only [VexEncodingMatchesSpec, expectedVexSpec] at hm
      omega }
  { cases hchk : checkVexInsn (.vfmadd231ps d s1 s2) expectedLen { encFma with opc := 0x18 } with
    | false => rfl
    | true =>
      exfalso
      have hm := (vex_opcode_check_sound.1 (.vfmadd231ps d s1 s2) expectedLen
        { encFma with opc := 0x18 }).mp hchk
      dsimp only [VexEncodingMatchesSpec, expectedVexSpec] at hm
      omega }
  { intro grp hno
    cases hchk : checkSimdFmaGroup grp with
    | false => rfl
    | true =>
      exfalso
      cases (vex_opcode_check_sound.2.2 grp hchk).2 with
      | intro e he =>
        exact hno e he.1 he.2.2.2.2.1 }
  { intro r' v' m' hflip
    cases hchk : checkVexInsn (.vfmadd231ps d s1 s2) expectedLen
        { encFma with reg := r', vvvv := v', rm := m' } with
    | false => rfl
    | true =>
      exfalso
      have hm' := (vex_opcode_check_sound.1 (.vfmadd231ps d s1 s2) expectedLen
        { encFma with reg := r', vvvv := v', rm := m' }).mp hchk
      have hreg := m_fma.2.2.2.2.2.2.1
      have hvvvv := m_fma.2.2.2.2.2.2.2.1
      have hrm := m_fma.2.2.2.2.2.2.2.2
      have hreg' := hm'.2.2.2.2.2.2.1
      have hvvvv' := hm'.2.2.2.2.2.2.2.1
      have hrm' := hm'.2.2.2.2.2.2.2.2
      have hv : encFma.vvvv = s1 := hvvvv s1 rfl
      have hv' : v' = s1 := hvvvv' s1 rfl
      cases hflip with
      | inl h1 => exact h1 (hreg'.trans hreg.symm)
      | inr h23 =>
        cases h23 with
        | inl h2 => exact h2 (hv'.trans hv.symm)
        | inr h3 => exact h3 (hrm'.trans hrm.symm) }

-- ============================================================================
-- 10. Unforgeable Proof-Tier Derivation (`proof_tier_unforgeable`)
-- ============================================================================

/-- Verifier proof tier derived inside `zero-tcb::verify_all` and recorded in
    `zero_ir::TrustBoundary`. -/
inductive ProofTier where
  | bitExactQFBV
  | floatApproxSafety
  | mirBarrierSafety
  deriving DecidableEq, Repr

/-- Deterministic tier classifier executed inside `zero-tcb`:
    - `hasHostEffect = true` -> `MirBarrierSafety`
    - `hasHostEffect = false /\ hasFloat = true` -> `FloatApproxSafety`
    - `hasHostEffect = false /\ hasFloat = false` -> `BitExactQFBV`. -/
def deriveProofTier (hasHostEffect hasFloat : Bool) : ProofTier :=
  if hasHostEffect then
    .mirBarrierSafety
  else if hasFloat then
    .floatApproxSafety
  else
    .bitExactQFBV

/-- Anti-forgery check: rejects any caller-supplied `claimed` tier that
    disagrees with `deriveProofTier hasHostEffect hasFloat`. -/
def checkProofTier (hasHostEffect hasFloat : Bool) (claimed : ProofTier) : Bool :=
  decide (deriveProofTier hasHostEffect hasFloat = claimed)

/-- Unforgeability and exact partition theorem for `ProofTier`:
    1. `deriveProofTier` uniquely classifies `MirBarrierSafety` (`hasHostEffect = true`),
       `FloatApproxSafety` (`hasHostEffect = false /\ hasFloat = true`), and
       `BitExactQFBV` (`hasHostEffect = false /\ hasFloat = false`);
    2. `checkProofTier` accepts `claimed` iff `claimed = deriveProofTier ...` and
       rejects any forged tier claim (e.g. claiming `BitExactQFBV` on a float or
       host-effect function);
    3. All three `ProofTier` constructors are pairwise distinct. -/
theorem proof_tier_unforgeable
    (hasHostEffect hasFloat : Bool) (claimed : ProofTier) :
    (deriveProofTier hasHostEffect hasFloat = .mirBarrierSafety <-> hasHostEffect = true) /\
    (deriveProofTier hasHostEffect hasFloat = .floatApproxSafety <->
      hasHostEffect = false /\ hasFloat = true) /\
    (deriveProofTier hasHostEffect hasFloat = .bitExactQFBV <->
      hasHostEffect = false /\ hasFloat = false) /\
    (checkProofTier hasHostEffect hasFloat claimed = true <->
      claimed = deriveProofTier hasHostEffect hasFloat) /\
    (Not (claimed = deriveProofTier hasHostEffect hasFloat) ->
      checkProofTier hasHostEffect hasFloat claimed = false) /\
    Not (ProofTier.mirBarrierSafety = ProofTier.bitExactQFBV) /\
    Not (ProofTier.floatApproxSafety = ProofTier.bitExactQFBV) /\
    Not (ProofTier.mirBarrierSafety = ProofTier.floatApproxSafety) := by
  cases hasHostEffect <;> cases hasFloat <;> cases claimed <;>
    simp [deriveProofTier, checkProofTier]

-- ============================================================================
-- 11. Aligned Scratch Stack Panel Verification (`scratch_panel_in_frame_sound`,
--     `scratch_panel_disjoint_from_spill`)
-- ============================================================================

/-- Memory access descriptor for sentinel `buf = u8::MAX` scratch-frame accesses. -/
inductive ScratchAccess where
  | constDisp (disp width : Nat)
  | guardedIdx (limit disp width : Nat)
  deriving DecidableEq, Repr

/-- Configuration checked by `zero-tcb::check_lowering::scratch_frame`. -/
structure ScratchFrameCfg where
  frameBytes : Nat
  panelLimit : Nat
  funcBufsLen : Nat
  stackSlotsEmpty : Bool
  hasEntryAlignPrologue : Bool
  rbpImmutableInBody : Bool
  allRetsHaveEpilogue : Bool
  minCalleeSaveDisp : Option Nat
  deriving DecidableEq, Repr

/-- Fail-closed scratch frame header and invariant checker. -/
def checkScratchFrameCfg (cfg : ScratchFrameCfg) : Bool :=
  let csOk := match cfg.minCalleeSaveDisp with
    | none => true
    | some d => decide (cfg.panelLimit <= d) && decide (d + 8 <= cfg.frameBytes)
  decide (32 <= cfg.frameBytes) &&
    decide (cfg.frameBytes <= 16384) &&
    decide (cfg.frameBytes % 32 = 0) &&
    decide (cfg.panelLimit <= cfg.frameBytes) &&
    decide (cfg.funcBufsLen < 255) &&
    cfg.stackSlotsEmpty &&
    cfg.hasEntryAlignPrologue &&
    cfg.rbpImmutableInBody &&
    cfg.allRetsHaveEpilogue &&
    csOk

/-- Fail-closed bounds checker for constant `[rsp + disp]` and dominating
    `CmpBranch(Ult, idx, Imm(limit))` guarded `[rsp + idx + disp]` accesses. -/
def checkScratchAccess (panelLimit : Nat) : ScratchAccess -> Bool
  | .constDisp disp width =>
    decide (0 < width) && decide (disp + width <= panelLimit)
  | .guardedIdx limit disp width =>
    decide (0 < width) && decide (0 < limit) &&
      decide ((limit - 1) + disp + width <= panelLimit)

/-- Runtime byte offset accessed by `ScratchAccess` at loop index `idx`. -/
def scratchAccessOffset (idx : Nat) : ScratchAccess -> Nat
  | .constDisp disp _ => disp
  | .guardedIdx _ disp _ => idx + disp

/-- Runtime index validity precondition enforced by dominating `Ult(idx, limit)`. -/
def ScratchIdxInRange (idx : Nat) : ScratchAccess -> Prop
  | .constDisp _ _ => True
  | .guardedIdx limit _ _ => idx < limit

/-- Access byte width of `ScratchAccess`. -/
def scratchAccessWidth : ScratchAccess -> Nat
  | .constDisp _ width => width
  | .guardedIdx _ _ width => width

/-- Soundness of aligned scratch-frame bounds and 32-byte alignment preservation:
    1. Any accepted `ScratchFrameCfg` and `ScratchAccess` keeps every accessed byte
       strictly below `panelLimit <= frameBytes`;
    2. Subtracting `frameBytes` (`frameBytes % 32 = 0`) from a 32-byte aligned `rsp`
       preserves 32-byte alignment;
    3. Any widened/unguarded index bound `(limit - 1) + disp + width > panelLimit`
       is deterministically rejected (`checkScratchAccess = false`). -/
theorem scratch_panel_in_frame_sound :
    (forall (cfg : ScratchFrameCfg) (acc : ScratchAccess) (idx : Nat),
      checkScratchFrameCfg cfg = true ->
      checkScratchAccess cfg.panelLimit acc = true ->
      ScratchIdxInRange idx acc ->
      0 < scratchAccessWidth acc /\
      scratchAccessOffset idx acc + scratchAccessWidth acc <= cfg.panelLimit /\
      cfg.panelLimit <= cfg.frameBytes) /\
    (forall (rspAligned frameBytes : Nat),
      rspAligned % 32 = 0 ->
      frameBytes % 32 = 0 ->
      frameBytes <= rspAligned ->
      (rspAligned - frameBytes) % 32 = 0) /\
    (forall (panelLimit limit disp width : Nat),
      panelLimit < (limit - 1) + disp + width ->
      checkScratchAccess panelLimit (.guardedIdx limit disp width) = false) := by
  refine And.intro ?_ (And.intro ?_ ?_)
  . intro cfg acc idx hcfg hacc hidx
    unfold checkScratchFrameCfg at hcfg
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hcfg
    have hpanel : cfg.panelLimit <= cfg.frameBytes := hcfg.1.1.1.1.1.1.2
    cases acc with
    | constDisp disp width =>
      unfold checkScratchAccess at hacc
      simp only [Bool.and_eq_true, decide_eq_true_eq] at hacc
      exact And.intro hacc.1 (And.intro hacc.2 hpanel)
    | guardedIdx limit disp width =>
      unfold checkScratchAccess at hacc
      simp only [Bool.and_eq_true, decide_eq_true_eq] at hacc
      unfold ScratchIdxInRange at hidx
      unfold scratchAccessOffset scratchAccessWidth
      have hw : 0 < width := hacc.1.1
      have hlim : 0 < limit := hacc.1.2
      have hbound : (limit - 1) + disp + width <= cfg.panelLimit := hacc.2
      have hidx_le : idx <= limit - 1 := by omega
      refine And.intro hw (And.intro ?_ hpanel)
      dsimp only [scratchAccessOffset, scratchAccessWidth]
      omega
  . intro rspAligned frameBytes hr hf hle
    have hq1 : rspAligned = 32 * (rspAligned / 32) := by omega
    have hq2 : frameBytes = 32 * (frameBytes / 32) := by omega
    have hsub : rspAligned - frameBytes = 32 * (rspAligned / 32 - frameBytes / 32) := by
      rw [Nat.mul_sub_left_distrib, <- hq1, <- hq2]
    rw [hsub, Nat.mul_mod_right]
  . intro panelLimit limit disp width hoob
    unfold checkScratchAccess
    dsimp only
    by_cases hw : 0 < width <;> by_cases hl : 0 < limit
    . simp only [hw, hl, decide_true, Bool.true_and, decide_eq_false_iff_not]
      omega
    . simp [hw, hl]
    . simp [hw, hl]
    . simp [hw, hl]

/-- Disjointness of sentinel `buf = 255` scratch panel from real IR buffers,
    cold spill slots (`stack_slots.is_empty()`), callee-save area `[panelLimit, frameBytes)`,
    and `rbp + 16 + 8*(argIdx - 6)` stack arguments:
    1. Sentinel `255` never collides with any buffer index `b < cfg.funcBufsLen`;
    2. Every scratch access `[off, off + width)` is strictly below any callee-save
       slot `[d, d + 8)` (`off + width <= d`);
    3. Every stack argument `[rbp + 16 + 8*(argIdx - 6)]` is strictly above
       the scratch frame `[rspFrame, rspFrame + cfg.frameBytes)`. -/
theorem scratch_panel_disjoint_from_spill :
    (forall (cfg : ScratchFrameCfg) (b : Nat),
      checkScratchFrameCfg cfg = true ->
      b < cfg.funcBufsLen ->
      Not (b = 255) /\ cfg.stackSlotsEmpty = true) /\
    (forall (cfg : ScratchFrameCfg) (acc : ScratchAccess) (idx d : Nat),
      checkScratchFrameCfg cfg = true ->
      checkScratchAccess cfg.panelLimit acc = true ->
      ScratchIdxInRange idx acc ->
      cfg.minCalleeSaveDisp = some d ->
      scratchAccessOffset idx acc + scratchAccessWidth acc <= d /\
      d + 8 <= cfg.frameBytes) /\
    (forall (rspFrame frameBytes rbpBase argIdx : Nat),
      rspFrame + frameBytes <= rbpBase ->
      6 <= argIdx ->
      rspFrame + frameBytes < rbpBase + 16 + 8 * (argIdx - 6)) := by
  refine And.intro ?_ (And.intro ?_ ?_)
  . intro cfg b hcfg hb
    unfold checkScratchFrameCfg at hcfg
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hcfg
    have hbuf : cfg.funcBufsLen < 255 := hcfg.1.1.1.1.1.2
    have hss : cfg.stackSlotsEmpty = true := hcfg.1.1.1.1.2
    exact And.intro (by omega) hss
  . intro cfg acc idx d hcfg hacc hidx hcs
    have hbounds := scratch_panel_in_frame_sound.1 cfg acc idx hcfg hacc hidx
    unfold checkScratchFrameCfg at hcfg
    rw [hcs] at hcfg
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hcfg
    have hd1 : cfg.panelLimit <= d := hcfg.2.1
    have hd2 : d + 8 <= cfg.frameBytes := hcfg.2.2
    exact And.intro (Nat.le_trans hbounds.2.1 hd1) hd2
  . intro rspFrame frameBytes rbpBase argIdx hle harg
    omega

-- ============================================================================
-- 12. Strict `0x0F 0x18 /1` (`prefetcht0`) & Def-Init Register Soundness
-- ============================================================================

/-- Decoded `0x0F 0x18` ModRM/liveness fields for `prefetcht0` verification. -/
structure PrefetchEncoding where
  opc1 : Nat
  opc2 : Nat
  md : Nat
  reg3 : Nat
  baseInit : Bool
  indexInit : Bool
  deriving DecidableEq, Repr

/-- Exact `prefetcht0` predicate: opcode `0x0F 0x18`, memory ModRM (`md < 3`),
    `/1` (`reg3 = 1`), and both base and optional index GPRs definitely initialized. -/
def PrefetchT0Valid (enc : PrefetchEncoding) : Prop :=
  enc.opc1 = 0x0F /\
  enc.opc2 = 0x18 /\
  enc.md < 3 /\
  enc.reg3 = 1 /\
  enc.baseInit = true /\
  enc.indexInit = true

/-- Executable `zero-tcb` `prefetcht0` check matching `binary.rs` + `def_init.rs`. -/
def checkPrefetchT0 (enc : PrefetchEncoding) : Bool :=
  decide (enc.opc1 = 0x0F) &&
    decide (enc.opc2 = 0x18) &&
    decide (enc.md < 3) &&
    decide (enc.reg3 = 1) &&
    enc.baseInit &&
    enc.indexInit

/-- Soundness and completeness of `checkPrefetchT0`: accepted iff `PrefetchT0Valid`. -/
theorem prefetch_t0_encoding_sound (enc : PrefetchEncoding) :
    checkPrefetchT0 enc = true <-> PrefetchT0Valid enc := by
  unfold checkPrefetchT0 PrefetchT0Valid
  simp [Bool.and_eq_true, and_assoc]

/-- Fail-closed rejection of invalid `0x0F 0x18` encodings:
    rejects `mod = 3`, any `/reg != 1`, uninitialized base GPR, and uninitialized
    index GPR. -/
theorem prefetch_invalid_modrm_rejected (enc : PrefetchEncoding) :
    (enc.md = 3 -> checkPrefetchT0 enc = false) /\
    (Not (enc.reg3 = 1) -> checkPrefetchT0 enc = false) /\
    (enc.baseInit = false -> checkPrefetchT0 enc = false) /\
    (enc.indexInit = false -> checkPrefetchT0 enc = false) := by
  refine And.intro ?_ (And.intro ?_ (And.intro ?_ ?_))
  . intro hmd
    unfold checkPrefetchT0
    rw [hmd]
    simp
  . intro hreg
    unfold checkPrefetchT0
    simp [hreg]
  . intro hbase
    unfold checkPrefetchT0
    rw [hbase]
    simp
  . intro hidx
    unfold checkPrefetchT0
    rw [hidx]
    simp

-- ============================================================================
-- 13. 512-Bit `0x62` EVEX Integer Opcode & Punning Verification
-- ============================================================================

/-- 512-bit AVX-512 EVEX integer machine operations. -/
inductive EvexIntOp where
  | vpaddd (dst src1 src2 : Nat)
  | vpaddq (dst src1 src2 : Nat)
  | vpsubd (dst src1 src2 : Nat)
  | vpsubq (dst src1 src2 : Nat)
  | vpxord (dst src1 src2 : Nat)
  | vpxorq (dst src1 src2 : Nat)
  | vpandd (dst src1 src2 : Nat)
  | vpord (dst src1 src2 : Nat)
  | vpmulld (dst src1 src2 : Nat)
  | vmovdqu32Load (dst src : Nat)
  | vmovdqu64Load (dst src : Nat)
  | vpbroadcastd (dst src : Nat)
  | vpbroadcastq (dst src : Nat)
  deriving DecidableEq, Repr

/-- Decoded 4-byte `0x62` EVEX instruction fields. -/
structure EvexIntEncoding where
  prefixByte : Nat
  map : Nat
  pp : Nat
  w : Bool
  ll : Nat
  opc : Nat
  reg : Nat
  vvvv : Nat
  rm : Nat
  zZero : Bool
  aaaZero : Bool
  bZero : Bool
  byteLen : Nat
  deriving DecidableEq, Repr

/-- Canonical `(map, pp, w, ll=2, opc, reg, vvvv, rm)` specification for 512-bit
    EVEX integer operations. -/
def expectedEvexIntSpec : EvexIntOp -> (Prod Nat (Prod Nat (Prod Bool (Prod Nat (Prod Nat (Prod Nat (Prod Nat Nat)))))))
  | .vpaddd d s1 s2 => (1, 1, false, 2, 0xFE, d, s1, s2)
  | .vpaddq d s1 s2 => (1, 1, true, 2, 0xD4, d, s1, s2)
  | .vpsubd d s1 s2 => (1, 1, false, 2, 0xFA, d, s1, s2)
  | .vpsubq d s1 s2 => (1, 1, true, 2, 0xFB, d, s1, s2)
  | .vpxord d s1 s2 => (1, 1, false, 2, 0xEF, d, s1, s2)
  | .vpxorq d s1 s2 => (1, 1, true, 2, 0xEF, d, s1, s2)
  | .vpandd d s1 s2 => (1, 1, false, 2, 0xDB, d, s1, s2)
  | .vpord d s1 s2 => (1, 1, false, 2, 0xEB, d, s1, s2)
  | .vpmulld d s1 s2 => (2, 1, false, 2, 0x40, d, s1, s2)
  | .vmovdqu32Load d s => (1, 2, false, 2, 0x6F, d, 0, s)
  | .vmovdqu64Load d s => (1, 2, true, 2, 0x6F, d, 0, s)
  | .vpbroadcastd d s => (2, 1, false, 2, 0x58, d, 0, s)
  | .vpbroadcastq d s => (2, 1, true, 2, 0x59, d, 0, s)

/-- Executable 512-bit EVEX integer instruction verifier. -/
def checkEvexIntInsn (op : EvexIntOp) (expectedLen : Nat) (enc : EvexIntEncoding) : Bool :=
  let sp := expectedEvexIntSpec op
  decide (enc.prefixByte = 0x62) &&
    enc.zZero &&
    enc.aaaZero &&
    enc.bZero &&
    decide (enc.byteLen = expectedLen) &&
    decide (enc.map = sp.1) &&
    decide (enc.pp = sp.2.1) &&
    decide (enc.w = sp.2.2.1) &&
    decide (enc.ll = sp.2.2.2.1) &&
    decide (enc.opc = sp.2.2.2.2.1) &&
    decide (enc.reg = sp.2.2.2.2.2.1) &&
    decide (enc.vvvv = sp.2.2.2.2.2.2.1) &&
    decide (enc.rm = sp.2.2.2.2.2.2.2)

/-- Specification predicate equating decoded EVEX fields to `expectedEvexIntSpec op`. -/
def EvexIntMatchesSpec (op : EvexIntOp) (expectedLen : Nat) (enc : EvexIntEncoding) : Prop :=
  let sp := expectedEvexIntSpec op
  enc.prefixByte = 0x62 /\
    enc.zZero = true /\
    enc.aaaZero = true /\
    enc.bZero = true /\
    enc.byteLen = expectedLen /\
    enc.map = sp.1 /\
    enc.pp = sp.2.1 /\
    enc.w = sp.2.2.1 /\
    enc.ll = sp.2.2.2.1 /\
    enc.opc = sp.2.2.2.2.1 /\
    enc.reg = sp.2.2.2.2.2.1 /\
    enc.vvvv = sp.2.2.2.2.2.2.1 /\
    enc.rm = sp.2.2.2.2.2.2.2

/-- Soundness and uniqueness of `checkEvexIntInsn`:
    1. `checkEvexIntInsn op expectedLen enc = true <-> EvexIntMatchesSpec op expectedLen enc`;
    2. Two EVEX operations sharing an accepted encoding must have identical specifications. -/
theorem evex_int_opcode_check_sound :
    (forall (op : EvexIntOp) (expectedLen : Nat) (enc : EvexIntEncoding),
      checkEvexIntInsn op expectedLen enc = true <->
        EvexIntMatchesSpec op expectedLen enc) /\
    (forall (op1 op2 : EvexIntOp) (len1 len2 : Nat) (enc : EvexIntEncoding),
      checkEvexIntInsn op1 len1 enc = true ->
      checkEvexIntInsn op2 len2 enc = true ->
      expectedEvexIntSpec op1 = expectedEvexIntSpec op2 /\ len1 = len2) := by
  refine And.intro ?_ ?_
  . intro op expectedLen enc
    unfold checkEvexIntInsn EvexIntMatchesSpec
    simp [Bool.and_eq_true, and_assoc]
  . intro op1 op2 len1 len2 enc h1 h2
    unfold checkEvexIntInsn at h1 h2
    simp only [Bool.and_eq_true, decide_eq_true_eq] at h1 h2
    have hl1 := h1.1.1.1.1.1.1.1.1.2
    have hm1 := h1.1.1.1.1.1.1.1.2
    have hp1 := h1.1.1.1.1.1.1.2
    have hw1 := h1.1.1.1.1.1.2
    have hll1 := h1.1.1.1.1.2
    have ho1 := h1.1.1.1.2
    have hr1 := h1.1.1.2
    have hv1 := h1.1.2
    have hrm1 := h1.2
    have hl2 := h2.1.1.1.1.1.1.1.1.2
    have hm2 := h2.1.1.1.1.1.1.1.2
    have hp2 := h2.1.1.1.1.1.1.2
    have hw2 := h2.1.1.1.1.1.2
    have hll2 := h2.1.1.1.1.2
    have ho2 := h2.1.1.1.2
    have hr2 := h2.1.1.2
    have hv2 := h2.1.2
    have hrm2 := h2.2
    refine And.intro ?_ (hl1.symm.trans hl2)
    have h_m : (expectedEvexIntSpec op1).1 = (expectedEvexIntSpec op2).1 := hm1.symm.trans hm2
    have h_p : (expectedEvexIntSpec op1).2.1 = (expectedEvexIntSpec op2).2.1 := hp1.symm.trans hp2
    have h_w : (expectedEvexIntSpec op1).2.2.1 = (expectedEvexIntSpec op2).2.2.1 := hw1.symm.trans hw2
    have h_ll : (expectedEvexIntSpec op1).2.2.2.1 = (expectedEvexIntSpec op2).2.2.2.1 := hll1.symm.trans hll2
    have h_o : (expectedEvexIntSpec op1).2.2.2.2.1 = (expectedEvexIntSpec op2).2.2.2.2.1 := ho1.symm.trans ho2
    have h_r : (expectedEvexIntSpec op1).2.2.2.2.2.1 = (expectedEvexIntSpec op2).2.2.2.2.2.1 := hr1.symm.trans hr2
    have h_v : (expectedEvexIntSpec op1).2.2.2.2.2.2.1 = (expectedEvexIntSpec op2).2.2.2.2.2.2.1 := hv1.symm.trans hv2
    have h_rm : (expectedEvexIntSpec op1).2.2.2.2.2.2.2 = (expectedEvexIntSpec op2).2.2.2.2.2.2.2 := hrm1.symm.trans hrm2
    cases hsp1 : expectedEvexIntSpec op1 with
    | mk m1 rest1 =>
      cases rest1 with
      | mk p1 rest1b =>
        cases rest1b with
        | mk w1 rest1c =>
          cases rest1c with
          | mk l1 rest1d =>
            cases rest1d with
            | mk o1 rest1e =>
              cases rest1e with
              | mk r1 rest1f =>
                cases rest1f with
                | mk v1 rm1 =>
                  cases hsp2 : expectedEvexIntSpec op2 with
                  | mk m2 rest2 =>
                    cases rest2 with
                    | mk p2 rest2b =>
                      cases rest2b with
                      | mk w2 rest2c =>
                        cases rest2c with
                        | mk l2 rest2d =>
                          cases rest2d with
                          | mk o2 rest2e =>
                            cases rest2e with
                            | mk r2 rest2f =>
                              cases rest2f with
                              | mk v2 rm2 =>
                                simp_all

/-- Fail-closed rejection of EVEX opcode punning, width/header tampering,
    `W`-bit mismatch (`vpaddd` vs `vpaddq`), and 1-bit register flips. -/
theorem evex_opcode_punning_rejected (d s1 s2 expectedLen : Nat) :
    let encPaddd : EvexIntEncoding :=
      { prefixByte := 0x62, map := 1, pp := 1, w := false, ll := 2,
        opc := 0xFE, reg := d, vvvv := s1, rm := s2,
        zZero := true, aaaZero := true, bZero := true, byteLen := expectedLen }
    let encPandd : EvexIntEncoding :=
      { prefixByte := 0x62, map := 1, pp := 1, w := false, ll := 2,
        opc := 0xDB, reg := d, vvvv := s1, rm := s2,
        zZero := true, aaaZero := true, bZero := true, byteLen := expectedLen }
    checkEvexIntInsn (.vpaddd d s1 s2) expectedLen { encPaddd with opc := 0xFA } = false /\
    checkEvexIntInsn (.vpandd d s1 s2) expectedLen { encPandd with opc := 0xEB } = false /\
    checkEvexIntInsn (.vpaddq d s1 s2) expectedLen encPaddd = false /\
    checkEvexIntInsn (.vpaddd d s1 s2) expectedLen { encPaddd with ll := 1 } = false /\
    checkEvexIntInsn (.vpaddd d s1 s2) expectedLen { encPaddd with prefixByte := 0xC4 } = false /\
    (forall (r' v' m' : Nat),
      (Not (r' = d) \/ Not (v' = s1) \/ Not (m' = s2)) ->
      checkEvexIntInsn (.vpaddd d s1 s2) expectedLen
        { encPaddd with reg := r', vvvv := v', rm := m' } = false) := by
  intro encPaddd encPandd
  refine And.intro ?_ (And.intro ?_ (And.intro ?_ (And.intro ?_ (And.intro ?_ ?_))))
  . unfold checkEvexIntInsn expectedEvexIntSpec
    simp
  . unfold checkEvexIntInsn expectedEvexIntSpec
    simp
  . unfold checkEvexIntInsn expectedEvexIntSpec
    simp
  . unfold checkEvexIntInsn expectedEvexIntSpec
    simp
  . unfold checkEvexIntInsn expectedEvexIntSpec
    simp
  . intro r' v' m' hne
    unfold checkEvexIntInsn expectedEvexIntSpec
    rcases hne with hr | hv | hm
    . simp [hr]
    . simp [hv]
    . simp [hm]

/-- Maximum stack allocation allowed with unrolled 4 KiB guard-page probing (128 KiB). -/
def maxProbedStackBytes : Nat := 131072

/-- Prologue stack-allocation step inside `blocks[0]` after `and rsp, -32`. -/
inductive ProbeStep where
  | subPage4096
  | probeRbpAtRsp
  | subRem (rem : Nat)
  deriving DecidableEq

/-- Unrolled `pages` consecutive `(sub rsp, 4096; mov [rsp], rbp)` pairs. -/
def repeatProbePairs : Nat -> List ProbeStep
  | 0 => []
  | n + 1 => .subPage4096 :: .probeRbpAtRsp :: repeatProbePairs n

/-- Canonical stack-allocation steps expected for `frameBytes`. -/
def expectedProbeSteps (frameBytes : Nat) : List ProbeStep :=
  if frameBytes <= 16384 then
    [.subRem frameBytes]
  else
    let pages := frameBytes / 4096
    let rem := frameBytes % 4096
    if rem = 0 then repeatProbePairs pages
    else repeatProbePairs pages ++ [.subRem rem]

/-- Executable verifier for `blocks[0]` aligned stack-probe prologues up to 128 KiB. -/
def checkStackProbePrologue (frameBytes : Nat) (steps : List ProbeStep) : Bool :=
  decide (32 <= frameBytes) &&
    decide (frameBytes <= maxProbedStackBytes) &&
    decide (frameBytes % 32 = 0) &&
    decide (steps = expectedProbeSteps frameBytes)

/-- Total stack bytes subtracted by `steps`. -/
def probedTotalAlloc : List ProbeStep -> Nat
  | [] => 0
  | .subPage4096 :: rest => 4096 + probedTotalAlloc rest
  | .probeRbpAtRsp :: rest => probedTotalAlloc rest
  | .subRem r :: rest => r + probedTotalAlloc rest

/-- Monotonic sequence of stack-pointer offsets touched by `mov [rsp], rbp`. -/
def probeOffsetsAux (acc : Nat) : List ProbeStep -> List Nat
  | [] => []
  | .subPage4096 :: rest => probeOffsetsAux (acc + 4096) rest
  | .probeRbpAtRsp :: rest => acc :: probeOffsetsAux acc rest
  | .subRem r :: rest => probeOffsetsAux (acc + r) rest

/-- Exact expected sequence `[base + 4096, base + 8192, ..., base + 4096 * n]` of probed pages. -/
def expectedPageOffsetsAux (base : Nat) : Nat -> List Nat
  | 0 => []
  | n + 1 => (base + 4096) :: expectedPageOffsetsAux (base + 4096) n

theorem probedTotalAlloc_append (xs ys : List ProbeStep) :
    probedTotalAlloc (xs ++ ys) = probedTotalAlloc xs + probedTotalAlloc ys := by
  induction xs with
  | nil => simp [probedTotalAlloc]
  | cons x xs ih =>
    cases x <;> simp [probedTotalAlloc, ih, Nat.add_assoc]

theorem probedTotalAlloc_repeatProbePairs (n : Nat) :
    probedTotalAlloc (repeatProbePairs n) = 4096 * n := by
  induction n with
  | zero => simp [repeatProbePairs, probedTotalAlloc]
  | succ n ih =>
    simp [repeatProbePairs, probedTotalAlloc, ih, Nat.mul_succ]
    omega

theorem probeOffsetsAux_repeatProbePairs (base n : Nat) :
    probeOffsetsAux base (repeatProbePairs n) = expectedPageOffsetsAux base n := by
  induction n generalizing base with
  | zero => simp [repeatProbePairs, probeOffsetsAux, expectedPageOffsetsAux]
  | succ n ih =>
    simp [repeatProbePairs, probeOffsetsAux, expectedPageOffsetsAux, ih]

theorem probeOffsetsAux_append_subRem (base r : Nat) (xs : List ProbeStep) :
    probeOffsetsAux base (xs ++ [.subRem r]) = probeOffsetsAux base xs := by
  induction xs generalizing base with
  | nil => simp [probeOffsetsAux]
  | cons x xs ih =>
    cases x <;> simp [probeOffsetsAux, ih]

/-- Soundness of the unrolled 4 KiB stack-probe prologue up to 128 KiB:
    1. Exact allocation sum equals `frameBytes`, and for `frameBytes > 16384`
       every 4 KiB guard page `[4096, 8192, ..., 4096 * (frameBytes / 4096)]`
       is monotonically touched without skipping a page;
    2. 32-byte stack alignment is preserved across the entire allocation. -/
theorem stack_probe_prologue_sound :
    (forall (frameBytes : Nat) (steps : List ProbeStep),
      checkStackProbePrologue frameBytes steps = true ->
      32 <= frameBytes /\
      frameBytes <= maxProbedStackBytes /\
      frameBytes % 32 = 0 /\
      probedTotalAlloc steps = frameBytes /\
      (16384 < frameBytes ->
        probeOffsetsAux 0 steps = expectedPageOffsetsAux 0 (frameBytes / 4096))) /\
    (forall (rspAligned frameBytes : Nat) (steps : List ProbeStep),
      rspAligned % 32 = 0 ->
      frameBytes <= rspAligned ->
      checkStackProbePrologue frameBytes steps = true ->
      (rspAligned - probedTotalAlloc steps) % 32 = 0) := by
  have hmain : forall (frameBytes : Nat) (steps : List ProbeStep),
      checkStackProbePrologue frameBytes steps = true ->
      32 <= frameBytes /\
      frameBytes <= maxProbedStackBytes /\
      frameBytes % 32 = 0 /\
      probedTotalAlloc steps = frameBytes /\
      (16384 < frameBytes ->
        probeOffsetsAux 0 steps = expectedPageOffsetsAux 0 (frameBytes / 4096)) := by
    intro frameBytes steps hchk
    unfold checkStackProbePrologue at hchk
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hchk
    have h32 := hchk.1.1.1
    have hmax := hchk.1.1.2
    have h32m := hchk.1.2
    have hsteps := hchk.2
    refine And.intro h32 (And.intro hmax (And.intro h32m (And.intro ?_ ?_)))
    . subst hsteps
      unfold expectedProbeSteps
      by_cases hle : frameBytes <= 16384
      . simp [hle, probedTotalAlloc]
      . simp only [hle, reduceIte]
        by_cases hrem : frameBytes % 4096 = 0
        . simp only [hrem, reduceIte, probedTotalAlloc_repeatProbePairs]
          omega
        . simp only [hrem, reduceIte, probedTotalAlloc_append,
            probedTotalAlloc_repeatProbePairs, probedTotalAlloc, Nat.add_zero]
          omega
    . intro hgt
      subst hsteps
      unfold expectedProbeSteps
      have hnle : Not (frameBytes <= 16384) := by omega
      simp only [hnle, reduceIte]
      by_cases hrem : frameBytes % 4096 = 0
      . simp [hrem, probeOffsetsAux_repeatProbePairs]
      . simp [hrem, probeOffsetsAux_append_subRem, probeOffsetsAux_repeatProbePairs]
  refine And.intro hmain ?_
  intro rspAligned frameBytes steps hrsp hle hchk
  have hs := hmain frameBytes steps hchk
  have hmod : frameBytes % 32 = 0 := hs.2.2.1
  have htot : probedTotalAlloc steps = frameBytes := hs.2.2.2.1
  rw [htot]
  have hq1 : rspAligned = 32 * (rspAligned / 32) := by omega
  have hq2 : frameBytes = 32 * (frameBytes / 32) := by omega
  have hsub : rspAligned - frameBytes = 32 * (rspAligned / 32 - frameBytes / 32) := by
    rw [Nat.mul_sub_left_distrib, <- hq1, <- hq2]
  rw [hsub, Nat.mul_mod_right]

/-- Fail-closed rejection of skipped 4 KiB guard-page probes (`sub rsp, 8192` or
    single unprobed `sub rsp, frameBytes` above 16 KiB) and allocations > 128 KiB. -/
theorem stack_probe_skip_or_overflow_rejected :
    (forall (frameBytes r : Nat),
      16384 < frameBytes ->
      checkStackProbePrologue frameBytes [.subRem r] = false) /\
    (forall (frameBytes : Nat) (steps : List ProbeStep),
      maxProbedStackBytes < frameBytes ->
      checkStackProbePrologue frameBytes steps = false) := by
  refine And.intro ?_ ?_
  . intro frameBytes r hgt
    unfold checkStackProbePrologue expectedProbeSteps
    have hnle : Not (frameBytes <= 16384) := by omega
    simp only [hnle, reduceIte, Bool.and_eq_false_imp, Bool.and_eq_true, decide_eq_true_eq,
      decide_eq_false_iff_not]
    intro _
    by_cases hrem : frameBytes % 4096 = 0
    . simp only [hrem, reduceIte]
      have hpages : 0 < frameBytes / 4096 := by omega
      cases hq : frameBytes / 4096 with
      | zero => omega
      | succ p => simp [repeatProbePairs]
    . simp only [hrem, reduceIte]
      have hpages : 0 < frameBytes / 4096 := by omega
      cases hq : frameBytes / 4096 with
      | zero => omega
      | succ p => simp [repeatProbePairs]
  . intro frameBytes steps hgt
    unfold checkStackProbePrologue
    have hnot : Not (frameBytes <= maxProbedStackBytes) := by omega
    simp [hnot]

/-- Real AVX2 pack/extend opcodes (`0x66 0x0F 0x38` = VEX `map=2, pp=1, W=0`). -/
inductive Avx2PackExtendOp where
  | vpackusdw
  | vpmovzxwd
  | vpmovzxdq
  deriving DecidableEq

/-- Decoded VEX header fields for AVX2 pack/extend verification. -/
structure VexPackExtendEncoding where
  map : Nat
  pp : Nat
  w : Bool
  vvvv : Nat
  md : Nat
  opc : Nat

/-- Executable VEX verifier matching `crates/zero-tcb/src/check_lowering/vex.rs`
    for `vpackusdw` (`0x2B`), `vpmovzxwd` (`0x33`), and `vpmovzxdq` (`0x35`). -/
def checkAvx2PackExtend (op : Avx2PackExtendOp) (enc : VexPackExtendEncoding) : Bool :=
  match op with
  | .vpackusdw =>
    decide (enc.map = 2) && decide (enc.pp = 1) && (!enc.w) &&
      decide (enc.md = 3) && decide (enc.opc = 0x2B)
  | .vpmovzxwd =>
    decide (enc.map = 2) && decide (enc.pp = 1) && (!enc.w) &&
      decide (enc.vvvv = 0) && decide (enc.opc = 0x33)
  | .vpmovzxdq =>
    decide (enc.map = 2) && decide (enc.pp = 1) && (!enc.w) &&
      decide (enc.vvvv = 0) && decide (enc.opc = 0x35)

/-- Specification predicate for `Avx2PackExtendOp`. -/
def Avx2PackExtendSpec (op : Avx2PackExtendOp) (enc : VexPackExtendEncoding) : Prop :=
  enc.map = 2 /\ enc.pp = 1 /\ enc.w = false /\
  match op with
  | .vpackusdw => enc.md = 3 /\ enc.opc = 0x2B
  | .vpmovzxwd => enc.vvvv = 0 /\ enc.opc = 0x33
  | .vpmovzxdq => enc.vvvv = 0 /\ enc.opc = 0x35

/-- Soundness and opcode injectivity of `checkAvx2PackExtend`. -/
theorem avx2_pack_extend_opcode_sound :
    (forall (op : Avx2PackExtendOp) (enc : VexPackExtendEncoding),
      checkAvx2PackExtend op enc = true <-> Avx2PackExtendSpec op enc) /\
    (forall (op1 op2 : Avx2PackExtendOp) (enc : VexPackExtendEncoding),
      checkAvx2PackExtend op1 enc = true ->
      checkAvx2PackExtend op2 enc = true ->
      op1 = op2) := by
  refine And.intro ?_ ?_
  . intro op enc
    cases op <;> unfold checkAvx2PackExtend Avx2PackExtendSpec <;>
      simp [Bool.and_eq_true, and_assoc]
  . intro op1 op2 enc h1 h2
    cases op1 <;> cases op2 <;>
      unfold checkAvx2PackExtend at h1 h2 <;>
      simp only [Bool.and_eq_true, decide_eq_true_eq] at h1 h2 <;>
      first | rfl | omega

/-- Fail-closed rejection of 1-bit opcode punning (`0x2B -> 0x2A`, `0x33 -> 0x31`,
    `0x35 -> 0x34`), `W`-bit tampering, wrong VEX map/pp, and non-register `vpackusdw`. -/
theorem avx2_pack_extend_punning_rejected :
    let enc2B : VexPackExtendEncoding :=
      { map := 2, pp := 1, w := false, vvvv := 0, md := 3, opc := 0x2B }
    let enc33 : VexPackExtendEncoding :=
      { map := 2, pp := 1, w := false, vvvv := 0, md := 0, opc := 0x33 }
    let enc35 : VexPackExtendEncoding :=
      { map := 2, pp := 1, w := false, vvvv := 0, md := 0, opc := 0x35 }
    checkAvx2PackExtend .vpackusdw { enc2B with opc := 0x2A } = false /\
    checkAvx2PackExtend .vpmovzxwd { enc33 with opc := 0x31 } = false /\
    checkAvx2PackExtend .vpmovzxdq { enc35 with opc := 0x34 } = false /\
    checkAvx2PackExtend .vpackusdw { enc2B with w := true } = false /\
    checkAvx2PackExtend .vpackusdw { enc2B with md := 0 } = false /\
    checkAvx2PackExtend .vpmovzxwd { enc33 with map := 1 } = false /\
    checkAvx2PackExtend .vpmovzxdq { enc35 with pp := 2 } = false := by
  decide

/-- Effective EVEX memory displacement in bytes: only `mod == 1` (`disp8`) is scaled
    by the tuple compression factor `tupleScale`; `mod == 0` and `mod == 2` (`disp32`)
    remain unscaled. -/
def evexEffectiveDisp (md : Nat) (rawDisp : Int) (tupleScale : Int) : Int :=
  if md == 1 then rawDisp * tupleScale else rawDisp

/-- When `md = 2` (`disp32`), EVEX displacement is never scaled by `tupleScale`. -/
theorem evex_disp32_unscaled (rawDisp tupleScale : Int) :
    evexEffectiveDisp 2 rawDisp tupleScale = rawDisp := by
  simp [evexEffectiveDisp]

/-- Positive EVEX compressed `disp8*N` soundness and `disp32` unscaled invariance:
    1. When `md = 1` and `tupleScale > 0`, checking `rawDisp * tupleScale + width <= limit`
       soundly bounds `evexEffectiveDisp md rawDisp tupleScale + width <= limit`.
    2. When `md = 2` (`disp32`), `evexEffectiveDisp` equals `rawDisp`. -/
theorem evex_disp8_sound_bound :
    (forall (md : Nat) (rawDisp tupleScale width limit : Int),
      md = 1 ->
      0 < tupleScale ->
      rawDisp * tupleScale + width <= limit ->
      evexEffectiveDisp md rawDisp tupleScale + width <= limit) /\
    (forall (rawDisp tupleScale : Int),
      evexEffectiveDisp 2 rawDisp tupleScale = rawDisp) := by
  refine And.intro ?_ ?_
  . intro md rawDisp tupleScale width limit hmd _htpos hbound
    subst hmd
    simp [evexEffectiveDisp]
    exact hbound
  . exact evex_disp32_unscaled

/-- Negative-knockout counterexample: for `vmovups zmm0, [rsp + 64]` (`md = 1`,
    `rawDisp = 1`, `tupleScale = 64`, `width = 64`) under `panel_limit = 96`,
    omitting `* 64` accepts `1 + 64 <= 96`, whereas the true scaled end offset
    `evexEffectiveDisp 1 1 64 + 64 = 128 > 96` rejects it (and fits at `limit = 128`). -/
theorem evex_disp8_unscaled_unsound_counterexample :
    let rawDisp : Int := 1
    let width : Int := 64
    let limit96 : Int := 96
    let limit128 : Int := 128
    rawDisp + width <= limit96 /\
    evexEffectiveDisp 1 rawDisp 64 + width = 128 /\
    limit96 < evexEffectiveDisp 1 rawDisp 64 + width /\
    evexEffectiveDisp 1 rawDisp 64 + width <= limit128 := by
  simp [evexEffectiveDisp]

-- ============================================================================
-- 10. Branchless Vector Monoid Loop TCB Invariant (`B_inner == 0`, `H_spill == 0`, `i + W <= len`)
-- ============================================================================

/-- TCB verification summary for a strip-mined branchless vector monoid loop iteration. -/
structure MonoidTcbLoopWitness where
  innerCondBranches : Nat
  hotSpills : Nat
  curIdx : Nat
  vecWidth : Nat
  sliceLen : Nat
  deriving DecidableEq, Repr

/-- Fail-closed TCB check enforcing `B_inner == 0`, `H_spill == 0`, `0 < W`,
    and non-speculative strip-mine bounds `i + W <= len`. -/
def checkBranchlessMonoidTcb (w : MonoidTcbLoopWitness) : Bool :=
  decide (w.innerCondBranches = 0) &&
    decide (w.hotSpills = 0) &&
    decide (0 < w.vecWidth) &&
    decide (w.curIdx + w.vecWidth <= w.sliceLen)

/-- Specification predicate for a verified branchless vector monoid loop step. -/
def BranchlessMonoidTcbSpec (w : MonoidTcbLoopWitness) : Prop :=
  w.innerCondBranches = 0 /\
    w.hotSpills = 0 /\
    0 < w.vecWidth /\
    w.curIdx + w.vecWidth <= w.sliceLen

/-- Soundness of `checkBranchlessMonoidTcb`: acceptance holds iff `B_inner = 0`,
    `H_spill = 0`, `0 < W`, and `i + W <= len`, which guarantees every vector lane
    access `i + lane` stays strictly in bounds `< sliceLen`. -/
theorem branchless_monoid_tcb_invariant :
    (forall (w : MonoidTcbLoopWitness),
      checkBranchlessMonoidTcb w = true <-> BranchlessMonoidTcbSpec w) /\
    (forall (w : MonoidTcbLoopWitness),
      checkBranchlessMonoidTcb w = true ->
      w.innerCondBranches = 0 /\ w.hotSpills = 0 /\
        forall (lane : Nat), lane < w.vecWidth -> w.curIdx + lane < w.sliceLen) := by
  refine And.intro ?_ ?_
  . intro w
    unfold checkBranchlessMonoidTcb BranchlessMonoidTcbSpec
    simp [Bool.and_eq_true, and_assoc]
  . intro w hw
    unfold checkBranchlessMonoidTcb at hw
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hw
    have h_b := hw.1.1.1
    have h_s := hw.1.1.2
    have _h_w := hw.1.2
    have h_bound := hw.2
    refine And.intro h_b (And.intro h_s ?_)
    intro lane hlane
    omega

/-- Negative-knockout theorems: any inner conditional branch (`B_inner > 0`),
    any hot spill (`H_spill > 0`), or any strip-mine over-read (`i + W > len`)
    is unconditionally rejected by `checkBranchlessMonoidTcb`. -/
theorem branchless_inner_zero_branches :
    (forall (w : MonoidTcbLoopWitness),
      w.innerCondBranches > 0 -> checkBranchlessMonoidTcb w = false) /\
    (forall (w : MonoidTcbLoopWitness),
      w.hotSpills > 0 -> checkBranchlessMonoidTcb w = false) /\
    (forall (w : MonoidTcbLoopWitness),
      w.curIdx + w.vecWidth > w.sliceLen -> checkBranchlessMonoidTcb w = false) /\
    checkBranchlessMonoidTcb
      { innerCondBranches := 1, hotSpills := 0, curIdx := 0, vecWidth := 32, sliceLen := 64 } = false /\
    checkBranchlessMonoidTcb
      { innerCondBranches := 0, hotSpills := 1, curIdx := 0, vecWidth := 32, sliceLen := 64 } = false /\
    checkBranchlessMonoidTcb
      { innerCondBranches := 0, hotSpills := 0, curIdx := 33, vecWidth := 32, sliceLen := 64 } = false := by
  refine And.intro ?_ (And.intro ?_ (And.intro ?_ (And.intro ?_ (And.intro ?_ ?_))))
  . intro w hb
    unfold checkBranchlessMonoidTcb
    have hne : Not (w.innerCondBranches = 0) := by omega
    simp [hne]
  . intro w hs
    unfold checkBranchlessMonoidTcb
    have hne : Not (w.hotSpills = 0) := by omega
    simp [hne]
  . intro w hoob
    unfold checkBranchlessMonoidTcb
    have hnle : Not (w.curIdx + w.vecWidth <= w.sliceLen) := by omega
    simp [hnle]
  . decide
  . decide
  . decide

end ZeroTcbSpec
