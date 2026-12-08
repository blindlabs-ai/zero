/-
  ZeroStorageLatticeSpec.lean -- Standalone Init-only Lean 4.36.0 specification,
  weighted pigeonhole lower bound, monotone tier-addition dominance, hot-loop
  zero-stack invariant, and paired negative-knockout proofs for the Platonic
  Unified Storage-Lattice Quotient:
    Imm(0) < Gpr(1) < Xmm(2) < Stack(10)

  Constraints:
  - Zero external packages (Lean 4 Init only, zero external imports).
  - Zero proof placeholders or bypasses (`sorry`, `axiom`, `admit`, `unsafe`,
    `partial`, `native_decide`, `ofReduceBool`, `ofReduceNat`).
  - Pure 7-bit ASCII only.
-/

namespace ZeroStorageLatticeSpec

-- ============================================================================
-- 1. Storage Lattice Tiers, Costs, Capacities, Eligibility & Locations
-- ============================================================================

inductive StorageTier where
  | imm
  | gpr
  | xmm
  | stack
  deriving DecidableEq, Repr

def tierRank : StorageTier -> Nat
  | .imm => 0
  | .gpr => 1
  | .xmm => 2
  | .stack => 3

def tierCost : StorageTier -> Nat
  | .imm => 0
  | .gpr => 1
  | .xmm => 2
  | .stack => 10

theorem tier_cost_monotone (a b : StorageTier) (h : tierRank a <= tierRank b) :
    tierCost a <= tierCost b := by
  cases a <;> cases b <;> simp [tierRank, tierCost] at h |-

structure StorageCaps where
  kGpr : Nat
  kXmm : Nat
  allowImm : Bool
  deriving DecidableEq, Repr

structure NodeEligibility where
  canImm : Bool
  canXmm : Bool
  isHot : Bool
  deriving DecidableEq, Repr

inductive StorageLoc where
  | imm
  | gpr (idx : Nat)
  | xmm (idx : Nat)
  | stack (slot : Nat)
  deriving DecidableEq, Repr

def locTier : StorageLoc -> StorageTier
  | .imm => .imm
  | .gpr _ => .gpr
  | .xmm _ => .xmm
  | .stack _ => .stack

def locCost (l : StorageLoc) : Nat :=
  tierCost (locTier l)

def locFitsCapsAndElig (caps : StorageCaps) (e : NodeEligibility) (l : StorageLoc) : Bool :=
  match l with
  | .imm => caps.allowImm && e.canImm
  | .gpr idx => decide (idx < caps.kGpr)
  | .xmm idx => e.canXmm && decide (idx < caps.kXmm)
  | .stack _ => !e.isHot

def locConflicts (a b : StorageLoc) : Bool :=
  match a, b with
  | .imm, _ => false
  | _, .imm => false
  | .gpr x, .gpr y => x == y
  | .xmm x, .xmm y => x == y
  | .stack x, .stack y => x == y
  | _, _ => false

-- ============================================================================
-- 2. Graph Plan Validity, Prefix Counting & Exact Cost Decomposition
-- ============================================================================

def ValidPlan
    (n : Nat)
    (caps : StorageCaps)
    (elig : Nat -> NodeEligibility)
    (interferes : Nat -> Nat -> Bool)
    (assign : Nat -> StorageLoc) : Prop :=
  (forall i, i < n -> locFitsCapsAndElig caps (elig i) (assign i) = true) /\
  (forall i j, i < n -> j < n -> i != j -> interferes i j = true ->
    locConflicts (assign i) (assign j) = false)

def IsClique (n : Nat) (interferes : Nat -> Nat -> Bool) : Prop :=
  forall i j, i < n -> j < n -> i != j -> interferes i j = true

def countBool (p : Nat -> Bool) : Nat -> Nat
  | 0 => 0
  | k + 1 => countBool p k + if p k then 1 else 0

theorem countBool_zero
    (p : Nat -> Bool) (k : Nat) (h : forall i, i < k -> p i = false) :
    countBool p k = 0 := by
  induction k with
  | zero => rfl
  | succ m ih =>
    have hm : countBool p m = 0 := ih (fun i hi => h i (Nat.lt_trans hi (Nat.lt_succ_self m)))
    have hpm : p m = false := h m (Nat.lt_succ_self m)
    simp [countBool, hm, hpm]

theorem countBool_le_of_imp
    (p q : Nat -> Bool) (k : Nat)
    (hImp : forall i, i < k -> p i = true -> q i = true) :
    countBool p k <= countBool q k := by
  induction k with
  | zero => simp [countBool]
  | succ m ih =>
    have hm := ih (fun i hi hp => hImp i (Nat.lt_trans hi (Nat.lt_succ_self m)) hp)
    simp only [countBool]
    cases hp : p m with
    | false =>
      simp
      omega
    | true =>
      have hq : q m = true := hImp m (Nat.lt_succ_self m) hp
      simp [hq]
      omega

theorem countBool_le_one_of_unique
    (p : Nat -> Bool) (k : Nat)
    (hUniq : forall i j, i < k -> j < k -> p i = true -> p j = true -> i = j) :
    countBool p k <= 1 := by
  induction k with
  | zero => simp [countBool]
  | succ m ih =>
    simp only [countBool]
    cases hpm : p m with
    | false =>
      have hm := ih (fun i j hi hj pi pj =>
        hUniq i j (Nat.lt_trans hi (Nat.lt_succ_self m)) (Nat.lt_trans hj (Nat.lt_succ_self m)) pi pj)
      simp
      omega
    | true =>
      have hZero : countBool p m = 0 := by
        apply countBool_zero
        intro i hi
        cases hpi : p i with
        | false => rfl
        | true =>
          have hEq : i = m := hUniq i m (Nat.lt_trans hi (Nat.lt_succ_self m)) (Nat.lt_succ_self m) hpi hpm
          omega
      rw [hZero]
      simp

theorem countBool_add_split
    (p q r : Nat -> Bool) (k : Nat)
    (hSplit : forall i, i < k ->
      (if r i then 1 else 0) = (if p i then 1 else 0) + (if q i then 1 else 0)) :
    countBool r k = countBool p k + countBool q k := by
  induction k with
  | zero => rfl
  | succ m ih =>
    have hm := ih (fun i hi => hSplit i (Nat.lt_trans hi (Nat.lt_succ_self m)))
    have hcur := hSplit m (Nat.lt_succ_self m)
    simp only [countBool]
    omega

def countImm (assign : Nat -> StorageLoc) (k : Nat) : Nat :=
  countBool (fun i => locTier (assign i) == .imm) k

def countGpr (assign : Nat -> StorageLoc) (k : Nat) : Nat :=
  countBool (fun i => locTier (assign i) == .gpr) k

def countXmm (assign : Nat -> StorageLoc) (k : Nat) : Nat :=
  countBool (fun i => locTier (assign i) == .xmm) k

def countStack (assign : Nat -> StorageLoc) (k : Nat) : Nat :=
  countBool (fun i => locTier (assign i) == .stack) k

def totalCost (assign : Nat -> StorageLoc) : Nat -> Nat
  | 0 => 0
  | k + 1 => totalCost assign k + locCost (assign k)

def countCanImm (elig : Nat -> NodeEligibility) (k : Nat) : Nat :=
  countBool (fun i => (elig i).canImm) k

def countCanXmm (elig : Nat -> NodeEligibility) (k : Nat) : Nat :=
  countBool (fun i => (elig i).canXmm) k

def countHotStack (elig : Nat -> NodeEligibility) (assign : Nat -> StorageLoc) (k : Nat) : Nat :=
  countBool (fun i => (elig i).isHot && (locTier (assign i) == .stack)) k

theorem locCost_step (l : StorageLoc) :
    locCost l =
      (if locTier l == .gpr then 1 else 0) +
      2 * (if locTier l == .xmm then 1 else 0) +
      10 * (if locTier l == .stack then 1 else 0) := by
  cases l <;> rfl

theorem locPart_step (l : StorageLoc) :
    (if locTier l == .imm then 1 else 0) +
    (if locTier l == .gpr then 1 else 0) +
    (if locTier l == .xmm then 1 else 0) +
    (if locTier l == .stack then 1 else 0) = 1 := by
  cases l <;> rfl

theorem total_cost_decomp (assign : Nat -> StorageLoc) (k : Nat) :
    totalCost assign k =
      countGpr assign k + 2 * countXmm assign k + 10 * countStack assign k := by
  induction k with
  | zero => rfl
  | succ m ih =>
    simp only [countGpr, countXmm, countStack] at ih |-
    simp only [totalCost, countBool]
    have hs := locCost_step (assign m)
    omega

theorem count_partition (assign : Nat -> StorageLoc) (k : Nat) :
    countImm assign k + countGpr assign k + countXmm assign k + countStack assign k = k := by
  induction k with
  | zero => rfl
  | succ m ih =>
    simp only [countImm, countGpr, countXmm, countStack] at ih |-
    simp only [countBool]
    have hp := locPart_step (assign m)
    omega

-- ============================================================================
-- 3. Constructive Pigeonhole Lemmas for Clique Register Capacity
-- ============================================================================

def isGprIdx (l : StorageLoc) (idx : Nat) : Bool :=
  match l with
  | .gpr x => x == idx
  | _ => false

def isGprLt (l : StorageLoc) (bound : Nat) : Bool :=
  match l with
  | .gpr x => decide (x < bound)
  | _ => false

def isXmmIdx (l : StorageLoc) (idx : Nat) : Bool :=
  match l with
  | .xmm x => x == idx
  | _ => false

def isXmmLt (l : StorageLoc) (bound : Nat) : Bool :=
  match l with
  | .xmm x => decide (x < bound)
  | _ => false

theorem pigeonhole_gpr_bound
    (n cap : Nat)
    (assign : Nat -> StorageLoc)
    (hBound : forall i, i < n -> forall x, assign i = .gpr x -> x < cap)
    (hDistinct : forall i j, i < n -> j < n -> i != j ->
      forall x, assign i = .gpr x -> assign j = .gpr x -> False) :
    countGpr assign n <= cap := by
  have hLtCap : forall bound,
      countBool (fun i => isGprLt (assign i) bound) n <= bound := by
    intro bound
    induction bound with
    | zero =>
      have hZ : countBool (fun i => isGprLt (assign i) 0) n = 0 := by
        apply countBool_zero
        intro i _
        cases assign i <;> simp [isGprLt]
      rw [hZ]
      exact Nat.le_refl 0
    | succ b ih =>
      have hSplit : countBool (fun i => isGprLt (assign i) (b + 1)) n =
          countBool (fun i => isGprLt (assign i) b) n +
          countBool (fun i => isGprIdx (assign i) b) n := by
        apply countBool_add_split
        intro i _
        cases assign i with
        | imm => simp [isGprLt, isGprIdx]
        | xmm _ => simp [isGprLt, isGprIdx]
        | stack _ => simp [isGprLt, isGprIdx]
        | gpr x =>
          simp only [isGprLt, isGprIdx]
          by_cases hlt : x < b
          { have hlt1 : x < b + 1 := Nat.lt_succ_of_lt hlt
            have hne : (x == b) = false := by
              cases hbeq : (x == b) with
              | false => rfl
              | true =>
                have heq : x = b := Nat.eq_of_beq_eq_true hbeq
                omega
            simp [hlt, hlt1, hne] }
          { by_cases heq : x = b
            { subst heq
              have hlt1 : x < x + 1 := Nat.lt_succ_self x
              have hnot : Not (x < x) := Nat.lt_irrefl x
              simp [hlt1, hnot] }
            { have hnot1 : Not (x < b + 1) := by omega
              have hne : (x == b) = false := by
                cases hbeq : (x == b) with
                | false => rfl
                | true =>
                  have hx : x = b := Nat.eq_of_beq_eq_true hbeq
                  exact False.elim (heq hx)
              simp [hlt, hnot1, hne] } }
      have hOne : countBool (fun i => isGprIdx (assign i) b) n <= 1 := by
        apply countBool_le_one_of_unique
        intro i j hi hj pi pj
        by_cases hij : i = j
        { exact hij }
        { have hne : (i != j) = true := by
            cases hbeq : (i == j) with
            | false => simp [bne, hbeq]
            | true =>
              have hEq := Nat.eq_of_beq_eq_true hbeq
              exact False.elim (hij hEq)
          cases hAi : assign i with
          | gpr xi =>
            cases hAj : assign j with
            | gpr xj =>
              rw [hAi] at pi; simp [isGprIdx] at pi
              rw [hAj] at pj; simp [isGprIdx] at pj
              rw [pi] at hAi
              rw [pj] at hAj
              exact False.elim (hDistinct i j hi hj hne b hAi hAj)
            | imm => rw [hAj] at pj; simp [isGprIdx] at pj
            | xmm _ => rw [hAj] at pj; simp [isGprIdx] at pj
            | stack _ => rw [hAj] at pj; simp [isGprIdx] at pj
          | imm => rw [hAi] at pi; simp [isGprIdx] at pi
          | xmm _ => rw [hAi] at pi; simp [isGprIdx] at pi
          | stack _ => rw [hAi] at pi; simp [isGprIdx] at pi }
      omega
  have hEqAll : countGpr assign n <= countBool (fun i => isGprLt (assign i) cap) n := by
    apply countBool_le_of_imp
    intro i hi hGpr
    cases hAi : assign i with
    | gpr x =>
      have hx : x < cap := hBound i hi x hAi
      simp [isGprLt, hx]
    | imm => rw [hAi] at hGpr; simp [locTier] at hGpr
    | xmm _ => rw [hAi] at hGpr; simp [locTier] at hGpr
    | stack _ => rw [hAi] at hGpr; simp [locTier] at hGpr
  exact Nat.le_trans hEqAll (hLtCap cap)

theorem pigeonhole_xmm_bound
    (n cap : Nat)
    (assign : Nat -> StorageLoc)
    (hBound : forall i, i < n -> forall x, assign i = .xmm x -> x < cap)
    (hDistinct : forall i j, i < n -> j < n -> i != j ->
      forall x, assign i = .xmm x -> assign j = .xmm x -> False) :
    countXmm assign n <= cap := by
  have hLtCap : forall bound,
      countBool (fun i => isXmmLt (assign i) bound) n <= bound := by
    intro bound
    induction bound with
    | zero =>
      have hZ : countBool (fun i => isXmmLt (assign i) 0) n = 0 := by
        apply countBool_zero
        intro i _
        cases assign i <;> simp [isXmmLt]
      rw [hZ]
      exact Nat.le_refl 0
    | succ b ih =>
      have hSplit : countBool (fun i => isXmmLt (assign i) (b + 1)) n =
          countBool (fun i => isXmmLt (assign i) b) n +
          countBool (fun i => isXmmIdx (assign i) b) n := by
        apply countBool_add_split
        intro i _
        cases assign i with
        | imm => simp [isXmmLt, isXmmIdx]
        | gpr _ => simp [isXmmLt, isXmmIdx]
        | stack _ => simp [isXmmLt, isXmmIdx]
        | xmm x =>
          simp only [isXmmLt, isXmmIdx]
          by_cases hlt : x < b
          { have hlt1 : x < b + 1 := Nat.lt_succ_of_lt hlt
            have hne : (x == b) = false := by
              cases hbeq : (x == b) with
              | false => rfl
              | true =>
                have heq : x = b := Nat.eq_of_beq_eq_true hbeq
                omega
            simp [hlt, hlt1, hne] }
          { by_cases heq : x = b
            { subst heq
              have hlt1 : x < x + 1 := Nat.lt_succ_self x
              have hnot : Not (x < x) := Nat.lt_irrefl x
              simp [hlt1, hnot] }
            { have hnot1 : Not (x < b + 1) := by omega
              have hne : (x == b) = false := by
                cases hbeq : (x == b) with
                | false => rfl
                | true =>
                  have hx : x = b := Nat.eq_of_beq_eq_true hbeq
                  exact False.elim (heq hx)
              simp [hlt, hnot1, hne] } }
      have hOne : countBool (fun i => isXmmIdx (assign i) b) n <= 1 := by
        apply countBool_le_one_of_unique
        intro i j hi hj pi pj
        by_cases hij : i = j
        { exact hij }
        { have hne : (i != j) = true := by
            cases hbeq : (i == j) with
            | false => simp [bne, hbeq]
            | true =>
              have hEq := Nat.eq_of_beq_eq_true hbeq
              exact False.elim (hij hEq)
          cases hAi : assign i with
          | xmm xi =>
            cases hAj : assign j with
            | xmm xj =>
              rw [hAi] at pi; simp [isXmmIdx] at pi
              rw [hAj] at pj; simp [isXmmIdx] at pj
              rw [pi] at hAi
              rw [pj] at hAj
              exact False.elim (hDistinct i j hi hj hne b hAi hAj)
            | imm => rw [hAj] at pj; simp [isXmmIdx] at pj
            | gpr _ => rw [hAj] at pj; simp [isXmmIdx] at pj
            | stack _ => rw [hAj] at pj; simp [isXmmIdx] at pj
          | imm => rw [hAi] at pi; simp [isXmmIdx] at pi
          | gpr _ => rw [hAi] at pi; simp [isXmmIdx] at pi
          | stack _ => rw [hAi] at pi; simp [isXmmIdx] at pi }
      omega
  have hEqAll : countXmm assign n <= countBool (fun i => isXmmLt (assign i) cap) n := by
    apply countBool_le_of_imp
    intro i hi hXmm
    cases hAi : assign i with
    | xmm x =>
      have hx : x < cap := hBound i hi x hAi
      simp [isXmmLt, hx]
    | imm => rw [hAi] at hXmm; simp [locTier] at hXmm
    | gpr _ => rw [hAi] at hXmm; simp [locTier] at hXmm
    | stack _ => rw [hAi] at hXmm; simp [locTier] at hXmm
  exact Nat.le_trans hEqAll (hLtCap cap)

-- ============================================================================
-- 4. Exact Closed-Form Weighted Lattice Pigeonhole Lower Bound
-- ============================================================================

def pigeonholeLatticeFloor (n mImm mXmm kGpr kXmm : Nat) : Nat :=
  let rem := n - mImm
  let usedGpr := if rem <= kGpr then rem else kGpr
  let remAfterGpr := rem - usedGpr
  let effXmm := if mXmm <= kXmm then mXmm else kXmm
  let usedXmm := if remAfterGpr <= effXmm then remAfterGpr else effXmm
  let usedStack := remAfterGpr - usedXmm
  usedGpr + 2 * usedXmm + 10 * usedStack

theorem lattice_pigeonhole_algebra
    (n mImm mXmm kGpr kXmm cImm cGpr cXmm cStk : Nat)
    (hPart : cImm + cGpr + cXmm + cStk = n)
    (hImm : cImm <= mImm)
    (hGpr : cGpr <= kGpr)
    (hXmmM : cXmm <= mXmm)
    (hXmmK : cXmm <= kXmm) :
    pigeonholeLatticeFloor n mImm mXmm kGpr kXmm <= cGpr + 2 * cXmm + 10 * cStk := by
  dsimp [pigeonholeLatticeFloor]
  repeat' split
  all_goals omega

/-- Theorem 1 (Weighted Lattice Pigeonhole Lower Bound):
    For any clique of size `n` with `m_imm = countCanImm elig n` and
    `m_xmm = countCanXmm elig n`, EVERY valid conflict-free storage assignment
    has total cost >= `pigeonholeLatticeFloor n m_imm m_xmm k_gpr k_xmm`. -/
theorem clique_pigeonhole_lower_bound
    (n : Nat)
    (caps : StorageCaps)
    (elig : Nat -> NodeEligibility)
    (interferes : Nat -> Nat -> Bool)
    (assign : Nat -> StorageLoc)
    (hClique : IsClique n interferes)
    (hValid : ValidPlan n caps elig interferes assign) :
    pigeonholeLatticeFloor n
      (if caps.allowImm then countCanImm elig n else 0)
      (countCanXmm elig n)
      caps.kGpr
      caps.kXmm <= totalCost assign n := by
  rw [total_cost_decomp]
  have hPart := count_partition assign n
  have hImm : countImm assign n <= (if caps.allowImm then countCanImm elig n else 0) := by
    by_cases hAllow : caps.allowImm
    { simp only [hAllow]
      apply countBool_le_of_imp
      intro i hi hLoc
      have hFit := hValid.1 i hi
      cases hAi : assign i with
      | imm =>
        rw [hAi] at hFit
        simp [locFitsCapsAndElig, hAllow] at hFit
        exact hFit
      | gpr _ => rw [hAi] at hLoc; simp [locTier] at hLoc
      | xmm _ => rw [hAi] at hLoc; simp [locTier] at hLoc
      | stack _ => rw [hAi] at hLoc; simp [locTier] at hLoc }
    { have hFalse : caps.allowImm = false := by
        cases hc : caps.allowImm <;> simp_all
      simp only [hFalse]
      have hZero : countImm assign n = 0 := by
        apply countBool_zero
        intro i hi
        have hFit := hValid.1 i hi
        cases hAi : assign i with
        | imm =>
          rw [hAi] at hFit
          simp [locFitsCapsAndElig, hFalse] at hFit
        | gpr _ => simp [locTier]
        | xmm _ => simp [locTier]
        | stack _ => simp [locTier]
      omega }
  have hGpr : countGpr assign n <= caps.kGpr := by
    apply pigeonhole_gpr_bound n caps.kGpr assign
    { intro i hi x hAi
      have hFit := hValid.1 i hi
      rw [hAi] at hFit
      simp [locFitsCapsAndElig] at hFit
      exact hFit }
    { intro i j hi hj hij x hAi hAj
      have hInt := hClique i j hi hj hij
      have hNoConf := hValid.2 i j hi hj hij hInt
      rw [hAi, hAj] at hNoConf
      simp [locConflicts] at hNoConf }
  have hXmmM : countXmm assign n <= countCanXmm elig n := by
    apply countBool_le_of_imp
    intro i hi hLoc
    have hFit := hValid.1 i hi
    cases hAi : assign i with
    | xmm _ =>
      rw [hAi] at hFit
      simp [locFitsCapsAndElig] at hFit
      exact hFit.1
    | imm => rw [hAi] at hLoc; simp [locTier] at hLoc
    | gpr _ => rw [hAi] at hLoc; simp [locTier] at hLoc
    | stack _ => rw [hAi] at hLoc; simp [locTier] at hLoc
  have hXmmK : countXmm assign n <= caps.kXmm := by
    apply pigeonhole_xmm_bound n caps.kXmm assign
    { intro i hi x hAi
      have hFit := hValid.1 i hi
      rw [hAi] at hFit
      simp [locFitsCapsAndElig] at hFit
      exact hFit.2 }
    { intro i j hi hj hij x hAi hAj
      have hInt := hClique i j hi hj hij
      have hNoConf := hValid.2 i j hi hj hij hInt
      rw [hAi, hAj] at hNoConf
      simp [locConflicts] at hNoConf }
  exact lattice_pigeonhole_algebra n
    (if caps.allowImm then countCanImm elig n else 0)
    (countCanXmm elig n)
    caps.kGpr
    caps.kXmm
    (countImm assign n)
    (countGpr assign n)
    (countXmm assign n)
    (countStack assign n)
    hPart hImm hGpr hXmmM hXmmK

-- ============================================================================
-- 5. Monotone Tier-Addition Dominance & Hot-Loop Zero-Stack Invariant
-- ============================================================================

/-- Theorem 2a (Monotone Tier-Addition Dominance -- Floor in `kXmm`):
    Adding XMM capacity `d` never increases the weighted lattice lower bound. -/
theorem floor_monotone_add_xmm (n mImm mXmm kGpr kXmm d : Nat) :
    pigeonholeLatticeFloor n mImm mXmm kGpr (kXmm + d) <=
      pigeonholeLatticeFloor n mImm mXmm kGpr kXmm := by
  dsimp [pigeonholeLatticeFloor]
  repeat' split
  all_goals omega

/-- Theorem 2b (Monotone Tier-Addition Dominance -- Floor in `mImm`):
    Enabling/adding `Imm` eligibility never increases the weighted lattice floor. -/
theorem floor_monotone_add_imm (n mImm mXmm kGpr kXmm d : Nat) :
    pigeonholeLatticeFloor n (mImm + d) mXmm kGpr kXmm <=
      pigeonholeLatticeFloor n mImm mXmm kGpr kXmm := by
  dsimp [pigeonholeLatticeFloor]
  repeat' split
  all_goals omega

/-- Theorem 2c (Monotone Plan Lifting -- Adding `Xmm` or `Imm` Preserves Validity):
    Every valid plan under `(kGpr, kXmm, allowImm)` remains valid with identical
    cost under `(kGpr, kXmm + d, true)`. Hence min achievable cost never increases. -/
theorem valid_plan_monotone_lift
    (n : Nat)
    (caps : StorageCaps)
    (d : Nat)
    (elig : Nat -> NodeEligibility)
    (interferes : Nat -> Nat -> Bool)
    (assign : Nat -> StorageLoc)
    (hValid : ValidPlan n caps elig interferes assign) :
    ValidPlan n { kGpr := caps.kGpr, kXmm := caps.kXmm + d, allowImm := true }
      elig interferes assign := by
  constructor
  { intro i hi
    have hFit := hValid.1 i hi
    cases hAi : assign i with
    | imm =>
      rw [hAi] at hFit
      simp [locFitsCapsAndElig] at hFit |-
      exact hFit.2
    | gpr x =>
      rw [hAi] at hFit
      simp [locFitsCapsAndElig] at hFit |-
      exact hFit
    | xmm x =>
      rw [hAi] at hFit
      simp [locFitsCapsAndElig] at hFit |-
      exact And.intro hFit.1 (Nat.lt_of_lt_of_le hFit.2 (Nat.le_add_right caps.kXmm d))
    | stack s =>
      rw [hAi] at hFit
      simp [locFitsCapsAndElig] at hFit |-
      exact hFit }
  { exact hValid.2 }

/-- Theorem 3 (Hot-Loop Zero-Stack Invariant):
    In any valid plan, every `isHot` node maps strictly inside `{Imm, Gpr, Xmm}`,
    so `countHotStack elig assign n = 0`. -/
theorem hot_loop_zero_stack
    (n : Nat)
    (caps : StorageCaps)
    (elig : Nat -> NodeEligibility)
    (interferes : Nat -> Nat -> Bool)
    (assign : Nat -> StorageLoc)
    (hValid : ValidPlan n caps elig interferes assign) :
    (forall i, i < n -> (elig i).isHot = true -> locTier (assign i) != .stack) /\
    countHotStack elig assign n = 0 := by
  constructor
  { intro i hi hHot
    have hFit := hValid.1 i hi
    cases hAi : assign i with
    | imm => simp [locTier]
    | gpr _ => simp [locTier]
    | xmm _ => simp [locTier]
    | stack _ =>
      rw [hAi] at hFit
      simp [locFitsCapsAndElig, hHot] at hFit }
  { unfold countHotStack
    apply countBool_zero
    intro i hi
    cases hHot : (elig i).isHot with
    | false => simp
    | true =>
      have hFit := hValid.1 i hi
      cases hAi : assign i with
      | imm => simp [locTier]
      | gpr _ => simp [locTier]
      | xmm _ => simp [locTier]
      | stack _ =>
        rw [hAi] at hFit
        simp [locFitsCapsAndElig, hHot] at hFit }

-- ============================================================================
-- 6. Computable Plan Verifier & Paired Negative Counterfactual Knockouts
-- ============================================================================

def listGetOpt {a : Type} : List a -> Nat -> Option a
  | [], _ => none
  | x :: _, 0 => some x
  | _ :: xs, k + 1 => listGetOpt xs k

def checkPairsConflictFree (assign : List StorageLoc) (edges : List (Prod Nat Nat)) : Bool :=
  edges.all fun (i, j) =>
    if i == j then true
    else
      match listGetOpt assign i, listGetOpt assign j with
      | some li, some lj => !locConflicts li lj
      | _, _ => false

def checkConcretePlan
    (caps : StorageCaps)
    (eligs : List NodeEligibility)
    (edges : List (Prod Nat Nat))
    (assign : List StorageLoc) : Bool :=
  (eligs.length == assign.length) &&
  ((List.zip eligs assign).all fun (e, l) => locFitsCapsAndElig caps e l) &&
  checkPairsConflictFree assign edges

/-- Theorem 4a (Negative Counterfactual Knockout -- Disabling XMM):
    On an 18-node clique with `kGpr = 14`, `mXmm = 4`, setting `kXmm = 0`
    strictly raises the minimum achievable cost (`22 < 54`). -/
theorem knockout_disable_xmm_strictly_worse :
    pigeonholeLatticeFloor 18 0 4 14 4 < pigeonholeLatticeFloor 18 0 4 14 0 := by
  decide

/-- Theorem 4b (Negative Counterfactual Knockout -- Disabling Imm):
    On an 18-node clique with `kGpr = 14`, `kXmm = 0`, disabling `Imm`
    (`mImm = 4 -> 0`) strictly raises the minimum achievable cost (`14 < 54`). -/
theorem knockout_disable_imm_strictly_worse :
    pigeonholeLatticeFloor 18 4 0 14 0 < pigeonholeLatticeFloor 18 0 0 14 0 := by
  decide

/-- Theorem 4c (Negative Knockout -- Conflict Violation Rejected):
    Two interfering nodes assigned the same `gpr 0` fail `checkConcretePlan`. -/
theorem knockout_conflict_gpr_rejected :
    checkConcretePlan
      { kGpr := 2, kXmm := 1, allowImm := true }
      [{ canImm := false, canXmm := false, isHot := false },
       { canImm := false, canXmm := false, isHot := false }]
      [(0, 1)]
      [.gpr 0, .gpr 0] = false := by
  rfl

/-- Theorem 4d (Negative Knockout -- Over-Capacity XMM Rejected):
    Assigning `xmm 1` when `kXmm = 1` fails `checkConcretePlan`. -/
theorem knockout_over_capacity_xmm_rejected :
    checkConcretePlan
      { kGpr := 2, kXmm := 1, allowImm := true }
      [{ canImm := false, canXmm := true, isHot := false }]
      []
      [.xmm 1] = false := by
  rfl

/-- Theorem 4e (Negative Knockout -- Hot-Loop Stack Spill Rejected):
    Assigning `stack 0` to an `isHot` node fails `checkConcretePlan`. -/
theorem knockout_hot_stack_rejected :
    checkConcretePlan
      { kGpr := 2, kXmm := 1, allowImm := true }
      [{ canImm := false, canXmm := false, isHot := true }]
      []
      [.stack 0] = false := by
  rfl

/-- Theorem 4f (Negative Knockout -- Ineligible Imm Rejected):
    Assigning `imm` to a non-rematerializable node fails `checkConcretePlan`. -/
theorem knockout_ineligible_imm_rejected :
    checkConcretePlan
      { kGpr := 2, kXmm := 1, allowImm := true }
      [{ canImm := false, canXmm := false, isHot := false }]
      []
      [.imm] = false := by
  rfl

end ZeroStorageLatticeSpec
