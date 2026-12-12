/-
  ZeroHotPathLoopSpec.lean -- Standalone Init-only Lean 4.36.0 specification,
  soundness, weak-commutativity, and paired negative-knockout proofs for
  Hot-Path / Cold-Exit `Theta` loop splitting (`[HotPureLoopPath, ColdLoopExitHost] = 0`).

  Motivation (breaking the Percolation Cliff):
  When a `Theta` loop contains a cold early-exit arm (`if err { mir_drop; return Err }`),
  coupling `condColdExit` + `coldExitEffect` inside the loop body makes the entire
  loop look effectful (`hasHost = true`) even though the continuing back-edge
  (`hotBody`) is 100% pure (`hostLog` invariant). Splitting the loop into:
    1. A 100% pure effect-free hot loop `runPureHotLoop` returning `(finalState, hitColdExit)`
    2. An outer cold-exit invocation `if hitColdExit then coldExitEffect finalState else finalState`
  preserves exact operational semantics for ALL `fuel : Nat` and ALL initial states `s0`,
  while isolating a pure hot island that commutes with disjoint outer cold host effects.

  Constraints:
  - Zero external packages (Lean 4 Init only, zero external imports).
  - Pure constructive/standard proofs only: zero proof placeholders, zero custom
    postulates, and zero kernel-reduction shortcuts.
  - Pure 7-bit ASCII only.
-/

namespace ZeroHotPathLoopSpec

-- ============================================================================
-- 1. Memory Model & Theta Loop State `S`
-- ============================================================================

abbrev Mem := Nat -> Nat

def memWrite (m : Mem) (addr val : Nat) : Mem :=
  fun a => if a = addr then val else m a

theorem memWrite_same (m : Mem) (a v : Nat) : memWrite m a v a = v := by
  unfold memWrite
  simp

theorem memWrite_other (m : Mem) (a b v : Nat) (h : b != a) :
    memWrite m a v b = m b := by
  unfold memWrite
  have hne : Not (b = a) := by
    intro heq
    rw [heq] at h
    simp at h
  simp [hne]

/-- `Theta` loop state: loop index `idx`, scalar accumulator `acc`,
    linear memory `mem`, and ordered host capability log `hostLog`. -/
structure S where
  idx : Nat
  acc : Nat
  mem : Mem
  hostLog : List Nat

/-- Observable tuple `(idx, acc, hostLog)` for concrete counterfactual checks. -/
def observable (s : S) : Prod Nat (Prod Nat (List Nat)) :=
  (s.idx, s.acc, s.hostLog)

/-- Pure back-edge invariant: `hotBody` never modifies `hostLog`. -/
def PreservesHostLog (f : S -> S) : Prop :=
  forall (s : S), (f s).hostLog = s.hostLog

-- ============================================================================
-- 2. Coupled `Theta` Loop vs. Split Pure Hot-Island + Outer Cold-Exit
-- ============================================================================

/-- Coupled `Theta` loop: checks `condHot` and `condColdExit` inside the loop
    body for up to `fuel` iterations, executing `coldExitEffect` inside the
    loop upon early exit and terminating immediately. -/
def runCoupledTheta
    (condHot condColdExit : S -> Bool)
    (hotBody coldExitEffect : S -> S) :
    Nat -> S -> S
  | 0, s => s
  | n + 1, s =>
    if condHot s then
      if condColdExit s then
        coldExitEffect s
      else
        runCoupledTheta condHot condColdExit hotBody coldExitEffect n (hotBody s)
    else
      s

/-- 100% pure effect-free hot loop: executes ONLY `hotBody` along continuing
    back-edges for up to `fuel` iterations, returning `(finalState, hitColdExit)`.
    Does not receive or invoke `coldExitEffect`. -/
def runPureHotLoop
    (condHot condColdExit : S -> Bool)
    (hotBody : S -> S) :
    Nat -> S -> Prod S Bool
  | 0, s => (s, false)
  | n + 1, s =>
    if condHot s then
      if condColdExit s then
        (s, true)
      else
        runPureHotLoop condHot condColdExit hotBody n (hotBody s)
    else
      (s, false)

/-- Split Hot-Island + Cold-Exit: executes `runPureHotLoop` first and invokes
    `coldExitEffect` OUTSIDE the loop iff `hitColdExit = true`. -/
def runSplitHotLoop
    (condHot condColdExit : S -> Bool)
    (hotBody coldExitEffect : S -> S)
    (fuel : Nat) (s0 : S) : S :=
  let res := runPureHotLoop condHot condColdExit hotBody fuel s0
  if res.2 then coldExitEffect res.1 else res.1

-- ============================================================================
-- 3. Soundness Theorems by Induction on `fuel : Nat`
-- ============================================================================

/-- Theorem 1: `runPureHotLoop` NEVER modifies `hostLog` for ANY `fuel : Nat`
    whenever `hotBody` preserves `hostLog`. -/
theorem pure_hot_loop_preserves_host_log
    (condHot condColdExit : S -> Bool)
    (hotBody : S -> S)
    (hPure : PreservesHostLog hotBody) :
    forall (fuel : Nat) (s0 : S),
      (runPureHotLoop condHot condColdExit hotBody fuel s0).1.hostLog = s0.hostLog := by
  intro fuel
  induction fuel with
  | zero =>
    intro s0
    rfl
  | succ n ih =>
    intro s0
    cases hHot : condHot s0 with
    | false =>
      simp [runPureHotLoop, hHot]
    | true =>
      cases hCold : condColdExit s0 with
      | true =>
        simp [runPureHotLoop, hHot, hCold]
      | false =>
        simp [runPureHotLoop, hHot, hCold]
        rw [ih (hotBody s0), hPure s0]

/-- Theorem 2: Exact Hot-Path / Cold-Exit Splitting Soundness.
    For EVERY `fuel : Nat`, EVERY initial state `s0 : S`, EVERY guards
    `(condHot, condColdExit)`, EVERY `hotBody`, and EVERY arbitrary
    `coldExitEffect`, running the split pure hot loop followed by an outer
    guarded `coldExitEffect` equals `runCoupledTheta` state-for-state. -/
theorem hot_path_cold_exit_split_sound
    (condHot condColdExit : S -> Bool)
    (hotBody coldExitEffect : S -> S) :
    forall (fuel : Nat) (s0 : S),
      runSplitHotLoop condHot condColdExit hotBody coldExitEffect fuel s0 =
        runCoupledTheta condHot condColdExit hotBody coldExitEffect fuel s0 := by
  intro fuel
  induction fuel with
  | zero =>
    intro s0
    rfl
  | succ n ih =>
    intro s0
    unfold runSplitHotLoop
    cases hHot : condHot s0 with
    | false =>
      simp [runPureHotLoop, runCoupledTheta, hHot]
    | true =>
      cases hCold : condColdExit s0 with
      | true =>
        simp [runPureHotLoop, runCoupledTheta, hHot, hCold]
      | false =>
        simpa [runSplitHotLoop, runPureHotLoop, runCoupledTheta, hHot, hCold] using ih (hotBody s0)

/-- Combined corollary bundling `hot_path_cold_exit_split_sound` with
    `pure_hot_loop_preserves_host_log` under `PreservesHostLog hotBody`. -/
theorem hot_path_cold_exit_split_and_pure_hot_sound
    (condHot condColdExit : S -> Bool)
    (hotBody coldExitEffect : S -> S)
    (hPure : PreservesHostLog hotBody) :
    forall (fuel : Nat) (s0 : S),
      runSplitHotLoop condHot condColdExit hotBody coldExitEffect fuel s0 =
        runCoupledTheta condHot condColdExit hotBody coldExitEffect fuel s0 /\
      (runPureHotLoop condHot condColdExit hotBody fuel s0).1.hostLog = s0.hostLog := by
  intro fuel s0
  exact And.intro
    (hot_path_cold_exit_split_sound condHot condColdExit hotBody coldExitEffect fuel s0)
    (pure_hot_loop_preserves_host_log condHot condColdExit hotBody hPure fuel s0)

-- ============================================================================
-- 4. Weak Commutativity `[PureHotLoop^k, ColdOuterHost] = 0`
-- ============================================================================

/-- Non-interference footprints between pure hot loop `(rL, wL)` and disjoint
    outer cold host effect `(rH, wH)`. -/
def DisjointFootprints (rL wL rH wH : Nat -> Prop) : Prop :=
  (forall a, Not (wL a /\ wH a)) /\
  (forall a, Not (rL a /\ wH a)) /\
  (forall a, Not (wL a /\ rH a))

/-- A guard/selector on `S` depends only on `(idx, acc)` and memory inside `rPred`. -/
def GuardReadsWithin (g : S -> Bool) (rPred : Nat -> Prop) : Prop :=
  forall (s1 s2 : S),
    s1.idx = s2.idx ->
    s1.acc = s2.acc ->
    (forall a, rPred a -> s1.mem a = s2.mem a) ->
    g s1 = g s2

/-- Pure hot-loop body footprint: preserves `hostLog`, writes memory only within
    `wL`, and reads only `(idx, acc)` and memory within `rL`. -/
structure PureHotFootprint (hotBody : S -> S) (rL wL : Nat -> Prop) : Prop where
  preservesHostLog : PreservesHostLog hotBody
  writesMemWithin : forall (s : S) (a : Nat), Not (wL a) -> (hotBody s).mem a = s.mem a
  readsIdxAccWithin : forall (s1 s2 : S),
    s1.idx = s2.idx -> s1.acc = s2.acc ->
    (forall a, rL a -> s1.mem a = s2.mem a) ->
    (hotBody s1).idx = (hotBody s2).idx /\ (hotBody s1).acc = (hotBody s2).acc
  readsMemWithin : forall (s1 s2 : S),
    s1.idx = s2.idx -> s1.acc = s2.acc ->
    (forall a, rL a -> s1.mem a = s2.mem a) ->
    forall a, wL a -> (hotBody s1).mem a = (hotBody s2).mem a

/-- Outer cold host footprint: preserves `(idx, acc)`, writes memory only within
    `wH`, and updates `(mem[wH], hostLog)` using only `(hostLog, mem[rH])`. -/
structure ColdOuterHostFootprint (coldHost : S -> S) (rH wH : Nat -> Prop) : Prop where
  preservesIdx : forall (s : S), (coldHost s).idx = s.idx
  preservesAcc : forall (s : S), (coldHost s).acc = s.acc
  writesMemWithin : forall (s : S) (a : Nat), Not (wH a) -> (coldHost s).mem a = s.mem a
  readsMemWithin : forall (s1 s2 : S),
    (forall a, rH a -> s1.mem a = s2.mem a) ->
    forall a, wH a -> (coldHost s1).mem a = (coldHost s2).mem a
  readsHostLogWithin : forall (s1 s2 : S),
    s1.hostLog = s2.hostLog ->
    (forall a, rH a -> s1.mem a = s2.mem a) ->
    (coldHost s1).hostLog = (coldHost s2).hostLog

/-- Single-step commutation between `hotBody` and `coldOuterHost` on full state `S`. -/
theorem hotBody_commutes_with_coldOuterHost
    (hotBody coldHost : S -> S) (rL wL rH wH : Nat -> Prop)
    (hHot : PureHotFootprint hotBody rL wL)
    (hCold : ColdOuterHostFootprint coldHost rH wH)
    (hDisj : DisjointFootprints rL wL rH wH)
    (hDecL : forall a, Decidable (wL a))
    (hDecH : forall a, Decidable (wH a))
    (s : S) :
    coldHost (hotBody s) = hotBody (coldHost s) := by
  have hWW := hDisj.1
  have hRW := hDisj.2.1
  have hWR := hDisj.2.2
  have hAgreeL : forall a, rL a -> s.mem a = (coldHost s).mem a := by
    intro a ha
    have hNotHa : Not (wH a) := fun hHa => hRW a (And.intro ha hHa)
    exact (hCold.writesMemWithin s a hNotHa).symm
  have hAgreeH : forall a, rH a -> (hotBody s).mem a = s.mem a := by
    intro a ha
    have hNotLa : Not (wL a) := fun hLa => hWR a (And.intro hLa ha)
    exact hHot.writesMemWithin s a hNotLa
  have hIdxAcc := hHot.readsIdxAccWithin s (coldHost s)
    (hCold.preservesIdx s).symm (hCold.preservesAcc s).symm hAgreeL
  have hIdx : (coldHost (hotBody s)).idx = (hotBody (coldHost s)).idx := by
    rw [hCold.preservesIdx (hotBody s)]
    exact hIdxAcc.1
  have hAcc : (coldHost (hotBody s)).acc = (hotBody (coldHost s)).acc := by
    rw [hCold.preservesAcc (hotBody s)]
    exact hIdxAcc.2
  have hLog : (coldHost (hotBody s)).hostLog = (hotBody (coldHost s)).hostLog := by
    rw [hHot.preservesHostLog (coldHost s)]
    exact hCold.readsHostLogWithin (hotBody s) s (hHot.preservesHostLog s) hAgreeH
  have hMem : (coldHost (hotBody s)).mem = (hotBody (coldHost s)).mem := by
    funext a
    cases hDecL a with
    | isTrue hLa =>
      have hNotHa : Not (wH a) := fun hHa => hWW a (And.intro hLa hHa)
      rw [hCold.writesMemWithin (hotBody s) a hNotHa]
      exact hHot.readsMemWithin s (coldHost s)
        (hCold.preservesIdx s).symm (hCold.preservesAcc s).symm hAgreeL a hLa
    | isFalse hNotLa =>
      cases hDecH a with
      | isTrue hHa =>
        rw [hHot.writesMemWithin (coldHost s) a hNotLa]
        exact hCold.readsMemWithin (hotBody s) s hAgreeH a hHa
      | isFalse hNotHa =>
        rw [hCold.writesMemWithin (hotBody s) a hNotHa]
        rw [hHot.writesMemWithin s a hNotLa]
        rw [hHot.writesMemWithin (coldHost s) a hNotLa]
        rw [hCold.writesMemWithin s a hNotHa]
  cases hLHS : coldHost (hotBody s) with
  | mk i1 a1 m1 l1 =>
    cases hRHS : hotBody (coldHost s) with
    | mk i2 a2 m2 l2 =>
      have hi : i1 = i2 := by
        simpa [hLHS, hRHS] using hIdx
      have ha : a1 = a2 := by
        simpa [hLHS, hRHS] using hAcc
      have hm : m1 = m2 := by
        simpa [hLHS, hRHS] using hMem
      have hl : l1 = l2 := by
        simpa [hLHS, hRHS] using hLog
      subst hi ha hm hl
      rfl

/-- Theorem 3: Iterated Weak Commutativity `[PureHotLoop^k, ColdOuterHost] = 0`.
    Composing `runPureHotLoop` (for ANY trip bound `fuel : Nat`) with a disjoint
    outer cold host effect `coldHost` commutes both on final state `S` and on the
    `hitColdExit : Bool` flag. -/
theorem hot_path_commutes_with_cold_outer_host
    (condHot condColdExit : S -> Bool)
    (hotBody coldHost : S -> S)
    (rL wL rH wH : Nat -> Prop)
    (hCondHot : GuardReadsWithin condHot rL)
    (hCondCold : GuardReadsWithin condColdExit rL)
    (hHot : PureHotFootprint hotBody rL wL)
    (hCold : ColdOuterHostFootprint coldHost rH wH)
    (hDisj : DisjointFootprints rL wL rH wH)
    (hDecL : forall a, Decidable (wL a))
    (hDecH : forall a, Decidable (wH a)) :
    forall (fuel : Nat) (s0 : S),
      let res := runPureHotLoop condHot condColdExit hotBody fuel s0
      runPureHotLoop condHot condColdExit hotBody fuel (coldHost s0) =
        (coldHost res.1, res.2) := by
  have hRW := hDisj.2.1
  intro fuel
  induction fuel with
  | zero =>
    intro s0
    rfl
  | succ n ih =>
    intro s0
    have hAgreeL : forall a, rL a -> s0.mem a = (coldHost s0).mem a := by
      intro a ha
      have hNotHa : Not (wH a) := fun hHa => hRW a (And.intro ha hHa)
      exact (hCold.writesMemWithin s0 a hNotHa).symm
    have hEqHot : condHot (coldHost s0) = condHot s0 :=
      (hCondHot s0 (coldHost s0)
        (hCold.preservesIdx s0).symm (hCold.preservesAcc s0).symm hAgreeL).symm
    have hEqCold : condColdExit (coldHost s0) = condColdExit s0 :=
      (hCondCold s0 (coldHost s0)
        (hCold.preservesIdx s0).symm (hCold.preservesAcc s0).symm hAgreeL).symm
    cases hHotGuard : condHot s0 with
    | false =>
      simp [runPureHotLoop, hEqHot, hHotGuard]
    | true =>
      cases hColdGuard : condColdExit s0 with
      | true =>
        simp [runPureHotLoop, hEqHot, hHotGuard, hEqCold, hColdGuard]
      | false =>
        simp only [runPureHotLoop, hEqHot, hHotGuard, hEqCold, hColdGuard, ite_true, Bool.false_eq_true, ite_false]
        have hStep : coldHost (hotBody s0) = hotBody (coldHost s0) :=
          hotBody_commutes_with_coldOuterHost
            hotBody coldHost rL wL rH wH hHot hCold hDisj hDecL hDecH s0
        rw [<- hStep]
        exact ih (hotBody s0)

-- ============================================================================
-- 5. Paired Negative Knockouts & Concrete Counterfactual (`S1 != S2`)
-- ============================================================================

/-- Impure continuing back-edge: appends `idx + 1` to `hostLog` on EVERY
    continuing iteration (`CapabilityCall` inside the hot loop). -/
def impureBackEdgeBody (s : S) : S :=
  let nextIdx := s.idx + 1
  { idx := nextIdx
  , acc := s.acc + nextIdx
  , mem := s.mem
  , hostLog := s.hostLog ++ [nextIdx] }

/-- Stripped hot body used by an invalid hoisting transformation that omits the
    per-iteration `CapabilityCall`. -/
def strippedHotBody (s : S) : S :=
  let nextIdx := s.idx + 1
  { idx := nextIdx
  , acc := s.acc + nextIdx
  , mem := s.mem
  , hostLog := s.hostLog }

/-- Erroneous single post-loop `CapabilityCall` hoisted out of `impureBackEdgeBody`. -/
def hoistedSinglePostCall (s : S) : S :=
  { idx := s.idx
  , acc := s.acc
  , mem := s.mem
  , hostLog := s.hostLog ++ [s.idx] }

def knockoutCondHot (s : S) : Bool := s.idx < 3
def knockoutCondCold (_ : S) : Bool := false
def knockoutId (s : S) : S := s

/-- Negative Knockout (`hot_path_impure_backedge_knockout`):
    1. `impureBackEdgeBody` violates `PreservesHostLog`.
    2. Executing the coupled loop with a `CapabilityCall` on the continuing hot
       back-edge for 3 iterations yields `hostLog = [1, 2, 3]`.
    3. Illegally stripping that call out of `runPureHotLoop` and hoisting it to
       a single post-loop invocation yields `hostLog = [3]`.
    4. `[1, 2, 3] != [3]`, proving why `PreservesHostLog hotBody` (`hasHost(L_hot) = false`)
       is non-vacuous and mandatory! -/
theorem hot_path_impure_backedge_knockout :
    let s0 : S := { idx := 0, acc := 0, mem := fun _ => 0, hostLog := [] }
    let actual := runCoupledTheta knockoutCondHot knockoutCondCold
      impureBackEdgeBody knockoutId 5 s0
    let bogusHoisted := hoistedSinglePostCall
      (runPureHotLoop knockoutCondHot knockoutCondCold strippedHotBody 5 s0).1
    Not (PreservesHostLog impureBackEdgeBody) /\
      actual.hostLog = [1, 2, 3] /\
      bogusHoisted.hostLog = [3] /\
      Not (actual.hostLog = bogusHoisted.hostLog) := by
  refine And.intro ?_ (And.intro ?_ (And.intro ?_ ?_))
  . intro hPres
    have h0 := hPres { idx := 0, acc := 0, mem := fun _ => 0, hostLog := [] }
    simp [impureBackEdgeBody] at h0
  . decide
  . decide
  . decide

-- Concrete counterfactual (`S1 != S2`) for Hot-Path / Cold-Exit splitting:
-- `cfCondHot`: iterate up to `idx < 4`
-- `cfCondColdExit`: trigger cold exit iff `mem[idx] == 99`
-- `cfHotBody`: pure back-edge (`idx += 1`, `acc += idx + 1`, `hostLog` unchanged)
-- `cfColdExitEffect`: logs host capability `77` ONCE and adds sentinel `1000` to `acc`.
def cfCondHot (s : S) : Bool := s.idx < 4
def cfCondColdExit (s : S) : Bool := s.mem s.idx == 99

def cfHotBody (s : S) : S :=
  let nextIdx := s.idx + 1
  { idx := nextIdx
  , acc := s.acc + nextIdx
  , mem := s.mem
  , hostLog := s.hostLog }

def cfColdExitEffect (s : S) : S :=
  { idx := s.idx
  , acc := s.acc + 1000
  , mem := s.mem
  , hostLog := s.hostLog ++ [77] }

theorem cfHotBody_preserves_host_log : PreservesHostLog cfHotBody := by
  intro s
  rfl

/-- Concrete counterfactual (`S1 != S2`):
    - `s1` (`mem[2] = 99`) runs 2 pure iterations (`idx = 0, 1`), hits `cfCondColdExit`
      at `iter = 2`, invokes `cfColdExitEffect` ONCE (`hostLog = [77]`), and finishes at
      observable `(2, 1003, [77])`.
    - `s2` (`mem = 0`) runs cleanly through all 4 iterations with `0` host calls
      (`hostLog = []`), finishing at observable `(4, 10, [])`.
    - `s1 != s2`, final observables `(2, 1003, [77]) != (4, 10, [])`, BOTH match
      `runSplitHotLoop = runCoupledTheta`, and dropping `cfColdExitEffect` on `s1`
      strictly breaks equivalence (`(2, 3, []) != (2, 1003, [77])`). -/
theorem hot_path_cold_exit_counterfactual :
    let s1 : S := { idx := 0, acc := 0, mem := memWrite (fun _ => 0) 2 99, hostLog := [] }
    let s2 : S := { idx := 0, acc := 0, mem := fun _ => 0, hostLog := [] }
    let pure1 := runPureHotLoop cfCondHot cfCondColdExit cfHotBody 6 s1
    let pure2 := runPureHotLoop cfCondHot cfCondColdExit cfHotBody 6 s2
    let split1 := runSplitHotLoop cfCondHot cfCondColdExit cfHotBody cfColdExitEffect 6 s1
    let coupled1 := runCoupledTheta cfCondHot cfCondColdExit cfHotBody cfColdExitEffect 6 s1
    let split2 := runSplitHotLoop cfCondHot cfCondColdExit cfHotBody cfColdExitEffect 6 s2
    let coupled2 := runCoupledTheta cfCondHot cfCondColdExit cfHotBody cfColdExitEffect 6 s2
    Not (s1.mem 2 = s2.mem 2) /\
      pure1.2 = true /\
      pure2.2 = false /\
      pure1.1.hostLog = [] /\
      pure2.1.hostLog = [] /\
      observable split1 = (2, 1003, [77]) /\
      observable split2 = (4, 10, []) /\
      Not (observable split1 = observable split2) /\
      Not (observable pure1.1 = observable coupled1) /\
      split1 = coupled1 /\
      split2 = coupled2 := by
  refine And.intro ?_ (And.intro ?_ (And.intro ?_ (And.intro ?_ (And.intro ?_
    (And.intro ?_ (And.intro ?_ (And.intro ?_ (And.intro ?_ (And.intro ?_ ?_)))))))))
  . simp [memWrite]
  . decide
  . decide
  . decide
  . decide
  . decide
  . decide
  . decide
  . decide
  . exact hot_path_cold_exit_split_sound cfCondHot cfCondColdExit cfHotBody cfColdExitEffect 6
      { idx := 0, acc := 0, mem := memWrite (fun _ => 0) 2 99, hostLog := [] }
  . exact hot_path_cold_exit_split_sound cfCondHot cfCondColdExit cfHotBody cfColdExitEffect 6
      { idx := 0, acc := 0, mem := fun _ => 0, hostLog := [] }

-- Axiom footprint verification (must print ONLY standard axioms or empty).
#print axioms pure_hot_loop_preserves_host_log
#print axioms hot_path_cold_exit_split_sound
#print axioms hot_path_cold_exit_split_and_pure_hot_sound
#print axioms hot_path_commutes_with_cold_outer_host
#print axioms hot_path_impure_backedge_knockout
#print axioms hot_path_cold_exit_counterfactual

end ZeroHotPathLoopSpec
