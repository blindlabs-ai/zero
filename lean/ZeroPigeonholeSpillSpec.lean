/-
  ZeroPigeonholeSpillSpec.lean -- Standalone Init-only Lean 4.36.0
  specification, pigeonhole spill lower-bound soundness, rematerialization
  non-minimality, and SpillSet disjoint-coalescing proofs.

  Constraints:
  - Lean 4 Init only (zero Mathlib, zero external imports).
  - Pure constructive/standard proofs only: zero `sorry`, zero `axiom`,
    zero `native_decide`, zero `ofReduceBool`/`ofReduceNat`.
  - Pure 7-bit ASCII only.
-/

namespace ZeroPigeonholeSpillSpec

-- ============================================================================
-- 1. Finite Pigeonhole Principle (`Fin m -> Fin k` Injectivity => `m <= k`)
-- ============================================================================

def Injective {A B : Type} (f : A -> B) : Prop :=
  forall (a b : A), f a = f b -> a = b

def findLastHitAux (k : Nat) (f : Nat -> Nat) : Nat -> Option Nat
  | 0 => none
  | n + 1 => if f n = k then some n else findLastHitAux k f n

theorem findLastHitAux_spec (k : Nat) (f : Nat -> Nat) :
    forall (n : Nat),
      (forall (i : Nat), findLastHitAux k f n = some i -> i < n /\ f i = k) /\
      (findLastHitAux k f n = none -> forall (i : Nat), i < n -> f i != k) := by
  intro n
  induction n with
  | zero =>
    apply And.intro
    . intro i h
      simp [findLastHitAux] at h
    . intro _ i hi
      omega
  | succ m ih =>
    apply And.intro
    . intro i h
      unfold findLastHitAux at h
      split at h
      . next heq =>
        injection h with him
        subst him
        exact And.intro (Nat.lt_succ_self m) heq
      . have h1 := ih.1 i h
        exact And.intro (Nat.lt_trans h1.1 (Nat.lt_succ_self m)) h1.2
    . intro hnone i hi
      unfold findLastHitAux at hnone
      split at hnone
      . simp at hnone
      . next hneq =>
        have hcases : i = m \/ i < m := by omega
        cases hcases with
        | inl heq =>
          subst heq
          exact bne_iff_ne.mpr hneq
        | inr hlt =>
          exact ih.2 hnone i hlt

def natSkip (x0 i : Nat) : Nat :=
  if i < x0 then i else i + 1

theorem natSkip_inj (x0 : Nat) :
    forall (a b : Nat), natSkip x0 a = natSkip x0 b -> a = b := by
  intro a b h
  unfold natSkip at h
  split at h <;> split at h <;> omega

theorem natSkip_ne (x0 i : Nat) : natSkip x0 i != x0 := by
  unfold natSkip
  split <;> apply bne_iff_ne.mpr <;> omega

theorem natSkip_lt {m x0 i : Nat} (hi : i < m) :
    natSkip x0 i < m + 1 := by
  unfold natSkip
  split <;> omega

theorem nat_inj_le :
    forall (k m : Nat) (f : Nat -> Nat),
      (forall i, i < m -> f i < k) ->
      (forall a b, a < m -> b < m -> f a = f b -> a = b) ->
      m <= k := by
  intro k
  induction k with
  | zero =>
    intro m f hbound _
    cases m with
    | zero => exact Nat.le_refl 0
    | succ m' =>
      have h0 : f 0 < 0 := hbound 0 (Nat.zero_lt_succ m')
      omega
  | succ k' ih =>
    intro m f hbound hinj
    cases m with
    | zero => exact Nat.zero_le (k' + 1)
    | succ m' =>
      have hspec := findLastHitAux_spec k' f (m' + 1)
      cases hfind : findLastHitAux k' f (m' + 1) with
      | none =>
        have hmiss := hspec.2 hfind
        have hm_le : m' + 1 <= k' := by
          apply ih (m' + 1) f
          . intro i hi
            have hb := hbound i hi
            have hne : Not (f i = k') := bne_iff_ne.mp (hmiss i hi)
            omega
          . exact hinj
        omega
      | some x0 =>
        have hhit := hspec.1 x0 hfind
        let g : Nat -> Nat := fun i => f (natSkip x0 i)
        have hm'_le : m' <= k' := by
          apply ih m' g
          . intro i hi
            have hskip_lt : natSkip x0 i < m' + 1 := natSkip_lt hi
            have hb := hbound (natSkip x0 i) hskip_lt
            have hne_idx : natSkip x0 i != x0 := natSkip_ne x0 i
            have hne_val : g i != k' := by
              apply bne_iff_ne.mpr
              intro hEq
              have hEq2 : f (natSkip x0 i) = f x0 := by
                rw [<- hhit.2] at hEq
                exact hEq
              have hidx := hinj (natSkip x0 i) x0 hskip_lt hhit.1 hEq2
              have hne_p := bne_iff_ne.mp hne_idx
              exact hne_p hidx
            have hne_val_p : Not (f (natSkip x0 i) = k') := bne_iff_ne.mp hne_val
            change f (natSkip x0 i) < k'
            omega
          . intro a b ha hb heq
            have ha_lt : natSkip x0 a < m' + 1 := natSkip_lt ha
            have hb_lt : natSkip x0 b < m' + 1 := natSkip_lt hb
            have hskip_eq := hinj (natSkip x0 a) (natSkip x0 b) ha_lt hb_lt heq
            exact natSkip_inj x0 a b hskip_eq
        omega

theorem fin_inj_le {m k : Nat} (f : Fin m -> Fin k) (hinj : Injective f) :
    m <= k := by
  let g : Nat -> Nat := fun i =>
    if h : i < m then (f (Fin.mk i h)).val else 0
  apply nat_inj_le k m g
  . intro i hi
    dsimp [g]
    split
    . exact (f (Fin.mk i _)).isLt
    . contradiction
  . intro a b ha hb heq
    dsimp [g] at heq
    simp [ha, hb] at heq
    have hfin := Fin.ext heq
    exact congrArg Fin.val (hinj _ _ hfin)

-- ============================================================================
-- 2. Clique Register Schedule & Spill Lower-Bound Soundness
-- ============================================================================

def countUnspilledAux (isSpilled : Nat -> Bool) : Nat -> Nat
  | 0 => 0
  | n + 1 => countUnspilledAux isSpilled n + (if isSpilled n then 0 else 1)

def countSpilledAux (isSpilled : Nat -> Bool) : Nat -> Nat
  | 0 => 0
  | n + 1 => countSpilledAux isSpilled n + (if isSpilled n then 1 else 0)

theorem count_partition (isSpilled : Nat -> Bool) :
    forall (n : Nat),
      countUnspilledAux isSpilled n + countSpilledAux isSpilled n = n := by
  intro n
  induction n with
  | zero => rfl
  | succ m ih =>
    unfold countUnspilledAux countSpilledAux
    cases isSpilled m <;> simp <;> omega

def nthUnspilled (isSpilled : Nat -> Bool) : Nat -> Nat -> Nat
  | 0, _ => 0
  | m + 1, idx =>
    if isSpilled m then
      nthUnspilled isSpilled m idx
    else if idx = countUnspilledAux isSpilled m then
      m
    else
      nthUnspilled isSpilled m idx

theorem nthUnspilled_spec (isSpilled : Nat -> Bool) :
    forall (n idx : Nat),
      idx < countUnspilledAux isSpilled n ->
      nthUnspilled isSpilled n idx < n /\
      isSpilled (nthUnspilled isSpilled n idx) = false /\
      (forall (idx2 : Nat), idx2 < countUnspilledAux isSpilled n ->
        nthUnspilled isSpilled n idx = nthUnspilled isSpilled n idx2 -> idx = idx2) := by
  intro n
  induction n with
  | zero =>
    intro idx hlt
    simp [countUnspilledAux] at hlt
  | succ m ih =>
    intro idx hlt
    cases hsp : isSpilled m with
    | true =>
      have hlt' : idx < countUnspilledAux isSpilled m := by
        simpa [countUnspilledAux, hsp] using hlt
      have hrec := ih idx hlt'
      apply And.intro
      . simp [nthUnspilled, hsp]
        exact Nat.lt_trans hrec.1 (Nat.lt_succ_self m)
      . apply And.intro
        . simp [nthUnspilled, hsp]
          exact hrec.2.1
        . intro idx2 hlt2 heq
          have hlt2' : idx2 < countUnspilledAux isSpilled m := by
            simpa [countUnspilledAux, hsp] using hlt2
          simp [nthUnspilled, hsp] at heq
          exact hrec.2.2 idx2 hlt2' heq
    | false =>
      have hlt_succ : idx < countUnspilledAux isSpilled m + 1 := by
        simpa [countUnspilledAux, hsp] using hlt
      by_cases heq_idx : idx = countUnspilledAux isSpilled m
      . apply And.intro
        . simp [nthUnspilled, hsp, heq_idx]
        . apply And.intro
          . simp [nthUnspilled, hsp, heq_idx]
          . intro idx2 hlt2 heq_val
            have hlt2_succ : idx2 < countUnspilledAux isSpilled m + 1 := by
              simpa [countUnspilledAux, hsp] using hlt2
            by_cases heq_idx2 : idx2 = countUnspilledAux isSpilled m
            . rw [heq_idx, heq_idx2]
            . have hlt2' : idx2 < countUnspilledAux isSpilled m := by omega
              have hrec2 := ih idx2 hlt2'
              simp [nthUnspilled, hsp, heq_idx, heq_idx2] at heq_val
              have hm_lt : nthUnspilled isSpilled m idx2 < m := hrec2.1
              omega
      . have hlt' : idx < countUnspilledAux isSpilled m := by omega
        have hrec := ih idx hlt'
        apply And.intro
        . simp [nthUnspilled, hsp, heq_idx]
          exact Nat.lt_trans hrec.1 (Nat.lt_succ_self m)
        . apply And.intro
          . simp [nthUnspilled, hsp, heq_idx]
            exact hrec.2.1
          . intro idx2 hlt2 heq_val
            have hlt2_succ : idx2 < countUnspilledAux isSpilled m + 1 := by
              simpa [countUnspilledAux, hsp] using hlt2
            by_cases heq_idx2 : idx2 = countUnspilledAux isSpilled m
            . simp [nthUnspilled, hsp, heq_idx, heq_idx2] at heq_val
              have hm_lt : nthUnspilled isSpilled m idx < m := hrec.1
              omega
            . have hlt2' : idx2 < countUnspilledAux isSpilled m := by omega
              simp [nthUnspilled, hsp, heq_idx, heq_idx2] at heq_val
              exact hrec.2.2 idx2 hlt2' heq_val

/-- A valid clique register schedule over `omega` mutually interfering live
    values with `k_avail` physical registers (`Fin k_avail`): every unspilled
    pair must receive distinct physical registers. -/
structure ValidCliqueSchedule (omega k_avail : Nat) where
  isSpilled : Nat -> Bool
  reg : Nat -> Fin k_avail
  distinct_regs :
    forall (i j : Nat),
      i < omega -> j < omega ->
      isSpilled i = false -> isSpilled j = false ->
      reg i = reg j -> i = j

def scheduleSpillCount {omega k_avail : Nat}
    (sch : ValidCliqueSchedule omega k_avail) : Nat :=
  countSpilledAux sch.isSpilled omega

def scheduleUnspilledCount {omega k_avail : Nat}
    (sch : ValidCliqueSchedule omega k_avail) : Nat :=
  countUnspilledAux sch.isSpilled omega

/-- Paired Soundness Theorem (Pigeonhole Lower Bound):
    For ANY clique width `omega : Nat`, ANY physical register count `k_avail : Nat`,
    and ANY valid register/spill schedule `sch`, the number of spilled values is
    at least `omega - k_avail`. -/
theorem pigeonhole_spill_lower_bound_sound
    (omega k_avail : Nat) (sch : ValidCliqueSchedule omega k_avail) :
    scheduleSpillCount sch >= omega - k_avail := by
  let u := scheduleUnspilledCount sch
  let pack : Fin u -> Fin k_avail := fun idx =>
    let orig := nthUnspilled sch.isSpilled omega idx.val
    sch.reg orig
  have hinj : Injective pack := by
    intro a b hab
    have ha := nthUnspilled_spec sch.isSpilled omega a.val a.isLt
    have hb := nthUnspilled_spec sch.isSpilled omega b.val b.isLt
    have hreg : sch.reg (nthUnspilled sch.isSpilled omega a.val) =
        sch.reg (nthUnspilled sch.isSpilled omega b.val) := hab
    have horig := sch.distinct_regs
      (nthUnspilled sch.isSpilled omega a.val)
      (nthUnspilled sch.isSpilled omega b.val)
      ha.1 hb.1 ha.2.1 hb.2.1 hreg
    have hidx := ha.2.2 b.val b.isLt horig
    exact Fin.ext hidx
  have hu_le : u <= k_avail := fin_inj_le pack hinj
  have hpart := count_partition sch.isSpilled omega
  have hpart' : u + scheduleSpillCount sch = omega := hpart
  omega

/-- Concrete GPR specialization (`k_avail = 14` x86-64 allocatable GPRs):
    a 15-node clique requires `>= 1` cold spill. -/
theorem gpr14_clique15_requires_spill
    (sch : ValidCliqueSchedule 15 14) :
    scheduleSpillCount sch >= 1 := by
  have h := pigeonhole_spill_lower_bound_sound 15 14 sch
  omega

-- ============================================================================
-- 3. Negative-Knockout Theorems (No Zero-Spill 15->14 & Non-Minimality)
-- ============================================================================

/-- Negative-Knockout 1: There exists NO injective 0-spill register assignment
    from a 15-clique (`Fin 15`) into 14 GPRs (`Fin 14`). -/
theorem zero_spill_15_into_14_knockout
    (f : Fin 15 -> Fin 14) (hinj : Injective f) : False := by
  have hle : 15 <= 14 := fin_inj_le f hinj
  omega

/-- Negative-Knockout 2: Zero-spill `ValidCliqueSchedule 15 14` is impossible. -/
theorem zero_spill_schedule_15_14_knockout
    (sch : ValidCliqueSchedule 15 14)
    (hzero : scheduleSpillCount sch = 0) : False := by
  have hge := gpr14_clique15_requires_spill sch
  omega

theorem countSpilledAux_all_false :
    forall (n : Nat), countSpilledAux (fun _ => false) n = 0 := by
  intro n
  induction n with
  | zero => rfl
  | succ m ih =>
    simp [countSpilledAux, ih]

/-- Rematerialization Achievability & Non-Minimality Knockout:
    When demand-rematerialization lowers the active clique width from `omega`
    to `omega_remat <= k_avail` (e.g., `15 -> 14`), a 0-spill schedule exists
    on `omega_remat`, whereas any un-rematerialized schedule spilling
    `s >= omega - k_avail` (with `omega > k_avail`) is strictly non-minimal
    above the remat-reduced bound `omega_remat - k_avail = 0`. -/
theorem remat_reduced_zero_spill_achievable
    (omega_remat k_avail : Nat) (hk_pos : 0 < k_avail) (hle : omega_remat <= k_avail) :
    exists (sch : ValidCliqueSchedule omega_remat k_avail),
      scheduleSpillCount sch = 0 := by
  refine Exists.intro {
    isSpilled := fun _ => false,
    reg := fun i => if h : i < k_avail then Fin.mk i h else Fin.mk 0 hk_pos,
    distinct_regs := fun i j hi hj _ _ heq => by
      have hik : i < k_avail := Nat.lt_of_lt_of_le hi hle
      have hjk : j < k_avail := Nat.lt_of_lt_of_le hj hle
      simp [hik, hjk] at heq
      exact heq
  } ?_
  exact countSpilledAux_all_false omega_remat

theorem non_minimal_above_remat_clique_knockout
    (omega omega_remat k_avail s : Nat)
    (h_orig : k_avail < omega)
    (h_remat : omega_remat < omega)
    (h_s : s >= omega - k_avail) :
    s > omega_remat - k_avail := by
  omega

-- ============================================================================
-- 4. SpillSet Disjoint-Liveness Coalescing Soundness & Interference Knockout
-- ============================================================================

def LiveDisjoint (liveA liveB : Nat -> Bool) : Prop :=
  forall (t : Nat), liveA t = true -> liveB t = true -> False

def ValidTwoSlotMap (liveA liveB : Nat -> Bool) (slotA slotB : Nat) : Prop :=
  slotA = slotB -> LiveDisjoint liveA liveB

/-- Soundness: disjoint live intervals allow coalescing two cold spills into
    one shared stack slot (`slotA = slotB = 0`). -/
theorem spill_set_disjoint_coalesce_sound
    (liveA liveB : Nat -> Bool) (hdisj : LiveDisjoint liveA liveB) :
    ValidTwoSlotMap liveA liveB 0 0 := by
  intro _
  exact hdisj

/-- Interference Knockout: if two cold spills are simultaneously live at some
    program point `t`, coalescing them into the same slot violates TCB
    stack-slot disjointness. -/
theorem spill_set_interfering_coalesce_knockout
    (liveA liveB : Nat -> Bool) (t : Nat)
    (ha : liveA t = true) (hb : liveB t = true)
    (hvalid : ValidTwoSlotMap liveA liveB 0 0) : False := by
  exact hvalid rfl t ha hb

end ZeroPigeonholeSpillSpec
