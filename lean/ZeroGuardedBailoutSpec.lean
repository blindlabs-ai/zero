/-
  ZeroGuardedBailoutSpec.lean -- Standalone Init-only Lean 4.36.0 specification,
  soundness, weak-commutativity, tri-regime partition, and paired
  negative-knockout / counterfactual proofs for v0.3.1 Guarded Safe Bailout.

  Motivation:
  Open-world Rust functions (`Holdout_8` / `Holdout_9`) often carry entry-level
  safety obligations (slice bounds `idx < len`, cursor `cur <= end`, non-zero
  divisor `d != 0`, signed subtraction without overflow) that do NOT hold
  unconditionally across all 2^64 bit-patterns, yet CAN be certified fail-closed
  without weakening `zero-tcb` soundness (`[opt, tcb] == 0`):
    - Regime I   (`uncondProven`): safe for ALL inputs (`guard = fun _ => true`).
    - Regime II  (`guardedSafeBailout`): explicit pure entry guard `guard`
      discharging `safe` (`forall x, guard x = true -> safe x = true`), falling
      back to fail-closed `bailout (bail x)` off-domain.
    - Regime III (`unprovenOpaque`): no sound guard discharges `safe`.

  Constraints:
  - Zero external packages (Lean 4 Init only, zero external imports).
  - Pure constructive/standard proofs only: zero proof placeholders, zero custom
    postulates, and zero kernel-reduction shortcuts.
  - Pure 7-bit ASCII only.
-/

namespace ZeroGuardedBailoutSpec

-- ============================================================================
-- 1. Explicit Machine Carriers & Guarded Execution Combinator
-- ============================================================================

/-- Pure entry precondition predicate over machine-encoded inputs `x : Nat`. -/
abbrev Pred := Nat -> Bool

/-- Safety obligation predicate over machine-encoded inputs `x : Nat`. -/
abbrev SafeOblig := Nat -> Bool

/-- Fast-path computational semantics on safe inputs. -/
abbrev FastSem := Nat -> Nat

/-- Fail-closed bailout code semantics on off-guard inputs. -/
abbrev BailSem := Nat -> Nat

/-- Explicit execution outcome distinguishing safe values, fail-closed
    bailouts, and memory/UB traps. -/
inductive ExecResult where
  | ok (v : Nat)
  | bailout (code : Nat)
  | trap_ub
  deriving DecidableEq, Repr

/-- Unconditional fast-path execution with explicit UB trap when `safe x` fails. -/
def execRaw (safe : SafeOblig) (fast : FastSem) (x : Nat) : ExecResult :=
  if safe x then ExecResult.ok (fast x) else ExecResult.trap_ub

/-- Guarded execution combinator: runs `execRaw safe fast x` when `guard x`
    holds, and otherwise exits fail-closed via `bailout (bail x)`. -/
def execGuarded
    (guard : Pred) (safe : SafeOblig) (fast : FastSem) (bail : BailSem)
    (x : Nat) : ExecResult :=
  if guard x then execRaw safe fast x else ExecResult.bailout (bail x)

/-- Guard soundness: every input accepted by `guard` satisfies `safe`. -/
def GuardDischarges (guard : Pred) (safe : SafeOblig) : Prop :=
  forall x, guard x = true -> safe x = true

/-- Pure entry precondition conjunction. -/
def andGuard (p q : Pred) : Pred :=
  fun x => p x && q x

-- ============================================================================
-- 2. Core Soundness, Weak-Commutativity, Conjunction & Embedding Theorems
-- ============================================================================

/-- Theorem 1 (`guarded_never_traps`):
    If `guard` discharges `safe` everywhere, then `execGuarded` NEVER produces
    `ExecResult.trap_ub` across ALL machine inputs `x : Nat`. -/
theorem guarded_never_traps
    (guard : Pred) (safe : SafeOblig) (fast : FastSem) (bail : BailSem)
    (hSound : forall x, guard x = true -> safe x = true) :
    forall x, (execGuarded guard safe fast bail x != ExecResult.trap_ub) = true := by
  intro x
  unfold execGuarded execRaw
  cases hG : guard x with
  | false =>
    simp
  | true =>
    have hS : safe x = true := hSound x hG
    simp [hS]

/-- Propositional corollary of `guarded_never_traps`: `execGuarded ... x` is
    strictly unequal to `ExecResult.trap_ub`. -/
theorem guarded_never_traps_ne
    (guard : Pred) (safe : SafeOblig) (fast : FastSem) (bail : BailSem)
    (hSound : forall x, guard x = true -> safe x = true) :
    forall x, Not (execGuarded guard safe fast bail x = ExecResult.trap_ub) := by
  intro x hEq
  have hNe := guarded_never_traps guard safe fast bail hSound x
  rw [hEq] at hNe
  simp at hNe

/-- Theorem 2 (`guarded_weak_commute_on_safe_domain`):
    For every `x` on the safe guarded domain (`guard x = true` and `safe x = true`),
    inserting the entry guard commutes identically with raw fast-path semantics:
    `[GuardInsert, SafeDomainSemantics] == 0`. -/
theorem guarded_weak_commute_on_safe_domain
    (guard : Pred) (safe : SafeOblig) (fast : FastSem) (bail : BailSem)
    (x : Nat) (hGuard : guard x = true) (_hSafe : safe x = true) :
    execGuarded guard safe fast bail x = execRaw safe fast x := by
  unfold execGuarded
  simp [hGuard]

/-- Safe-domain evaluation reduces directly to `ExecResult.ok (fast x)`. -/
theorem guarded_on_safe_domain_is_ok
    (guard : Pred) (safe : SafeOblig) (fast : FastSem) (bail : BailSem)
    (x : Nat) (hGuard : guard x = true) (hSafe : safe x = true) :
    execGuarded guard safe fast bail x = ExecResult.ok (fast x) := by
  rw [guarded_weak_commute_on_safe_domain guard safe fast bail x hGuard hSafe]
  unfold execRaw
  simp [hSafe]

/-- Theorem 3 (`conjunction_guard_commutes_and_assoc`):
    Pure entry precondition conjunction `andGuard p q x := p x && q x` is
    commutative, associative, idempotent, and monotone (discharges both
    `safe1` and `safe2` simultaneously without trap reordering). -/
theorem conjunction_guard_commutes_and_assoc :
    (forall (p q : Pred) (x : Nat), andGuard p q x = andGuard q p x) /\
    (forall (p q r : Pred) (x : Nat),
      andGuard (andGuard p q) r x = andGuard p (andGuard q r) x) /\
    (forall (p : Pred) (x : Nat), andGuard p p x = p x) /\
    (forall (p q : Pred) (safe1 safe2 : SafeOblig) (fast : FastSem) (bail : BailSem),
      (forall x, p x = true -> safe1 x = true) ->
      (forall x, q x = true -> safe2 x = true) ->
      (forall x, andGuard p q x = true ->
        safe1 x = true /\ safe2 x = true /\ andGuard safe1 safe2 x = true) /\
      (forall x,
        (execGuarded (andGuard p q) (andGuard safe1 safe2) fast bail x !=
          ExecResult.trap_ub) = true) /\
      (forall x,
        execGuarded (andGuard p q) (andGuard safe1 safe2) fast bail x =
        execGuarded (andGuard q p) (andGuard safe2 safe1) fast bail x)) := by
  refine And.intro ?_ (And.intro ?_ (And.intro ?_ ?_))
  . intro p q x
    unfold andGuard
    cases p x <;> cases q x <;> rfl
  . intro p q r x
    unfold andGuard
    cases p x <;> cases q x <;> cases r x <;> rfl
  . intro p x
    unfold andGuard
    cases p x <;> rfl
  . intro p q safe1 safe2 fast bail hP hQ
    have hBoth : forall x, andGuard p q x = true ->
        safe1 x = true /\ safe2 x = true /\ andGuard safe1 safe2 x = true := by
      intro x hAnd
      unfold andGuard at hAnd
      cases hp : p x with
      | false =>
        simp [hp] at hAnd
      | true =>
        cases hq : q x with
        | false =>
          simp [hp, hq] at hAnd
        | true =>
          have hs1 := hP x hp
          have hs2 := hQ x hq
          refine And.intro hs1 (And.intro hs2 ?_)
          unfold andGuard
          simp [hs1, hs2]
    refine And.intro hBoth (And.intro ?_ ?_)
    . apply guarded_never_traps
      intro x hAnd
      exact (hBoth x hAnd).2.2
    . intro x
      unfold execGuarded execRaw andGuard
      cases hp : p x <;> cases hq : q x <;> cases hs1 : safe1 x <;> cases hs2 : safe2 x <;> rfl

/-- Theorem 4 (`guarded_refines_uncond_when_tautology`):
    When `guard = fun _ => true` and `safe` holds unconditionally, `execGuarded`
    equals `ExecResult.ok (fast x)` everywhere (Regime I embeds canonically into
    Regime II with zero bailouts and zero traps). -/
theorem guarded_refines_uncond_when_tautology
    (safe : SafeOblig) (fast : FastSem) (bail : BailSem)
    (hAllSafe : forall x, safe x = true) :
    forall x, execGuarded (fun _ => true) safe fast bail x = ExecResult.ok (fast x) := by
  intro x
  unfold execGuarded execRaw
  simp [hAllSafe x]

-- ============================================================================
-- 3. Tri-Regime Partition & Anti-Inflation Classifier
-- ============================================================================

/-- Tri-Regime certification classification for open-world Rust functions. -/
inductive Regime where
  | uncondProven
  | guardedSafeBailout
  | unprovenOpaque
  deriving DecidableEq, Repr

/-- Semantic specification of each certification regime for a `(guard, safe)` pair:
    - `uncondProven`: `safe` holds for ALL inputs `x : Nat` (no bailout needed).
    - `guardedSafeBailout`: `safe` fails on at least one input, yet `guard`
      discharges `safe` for every accepted input.
    - `unprovenOpaque`: `guard` fails to discharge `safe` on at least one input. -/
def InRegime (guard : Pred) (safe : SafeOblig) : Regime -> Prop
  | Regime.uncondProven => forall x, safe x = true
  | Regime.guardedSafeBailout =>
      Not (forall x, safe x = true) /\ (forall x, guard x = true -> safe x = true)
  | Regime.unprovenOpaque =>
      Not (forall x, guard x = true -> safe x = true)

/-- Bounded universal check `forall x < bound, p x = true`. -/
def allBelow : Nat -> (Nat -> Bool) -> Bool
  | 0, _ => true
  | n + 1, p => p n && allBelow n p

theorem allBelow_sound (bound : Nat) (p : Nat -> Bool) :
    allBelow bound p = true -> forall x, x < bound -> p x = true := by
  induction bound with
  | zero =>
    intro _ x hx
    omega
  | succ n ih =>
    intro hAll x hx
    unfold allBelow at hAll
    cases hp : p n with
    | false =>
      simp [hp] at hAll
    | true =>
      simp [hp] at hAll
      cases Nat.eq_or_lt_of_le (Nat.le_of_lt_succ hx) with
      | inl hEq =>
        rw [hEq]
        exact hp
      | inr hLt =>
        exact ih hAll x hLt

theorem allBelow_false_of_witness (bound : Nat) (p : Nat -> Bool)
    (x : Nat) (hx : x < bound) (hBad : p x = false) :
    allBelow bound p = false := by
  cases hAll : allBelow bound p with
  | false => rfl
  | true =>
    have hTrue := allBelow_sound bound p hAll x hx
    rw [hTrue] at hBad
    cases hBad

/-- Executable bounded classifier mapping `(guard, safe)` over `[0, bound)` to
    a unique `Regime`. -/
def classifyRegimeBounded (bound : Nat) (guard : Pred) (safe : SafeOblig) : Regime :=
  if allBelow bound safe then
    Regime.uncondProven
  else if allBelow bound (fun x => !guard x || safe x) then
    Regime.guardedSafeBailout
  else
    Regime.unprovenOpaque

/-- Noncomputable exact semantic classifier over all `Nat` using `Classical.propDecidable`. -/
noncomputable def classifyRegime (guard : Pred) (safe : SafeOblig) : Regime :=
  letI := Classical.propDecidable
  if (forall x, safe x = true) then
    Regime.uncondProven
  else if (forall x, guard x = true -> safe x = true) then
    Regime.guardedSafeBailout
  else
    Regime.unprovenOpaque

/-- Theorem 5 (`tri_regime_partition_disjoint`):
    1. Every `(guard, safe)` belongs to a UNIQUE semantic `Regime` (`InRegime`),
       and `classifyRegime` selects that unique regime.
    2. Pairwise disjointness: no `(guard, safe)` can inhabit two distinct regimes.
    3. Anti-inflation law (forbids Regime II -> Regime I inflation): ANY failing
       witness `safe x_bad = false` makes `InRegime guard safe Regime.uncondProven`
       false, forces `classifyRegime guard safe != Regime.uncondProven`, AND for
       every `bound > x_bad` forces `classifyRegimeBounded bound guard safe != Regime.uncondProven`. -/
theorem tri_regime_partition_disjoint :
    (forall (guard : Pred) (safe : SafeOblig),
      InRegime guard safe (classifyRegime guard safe) /\
      (forall r : Regime, InRegime guard safe r -> r = classifyRegime guard safe)) /\
    (forall (guard : Pred) (safe : SafeOblig) (r1 r2 : Regime),
      InRegime guard safe r1 -> InRegime guard safe r2 -> r1 = r2) /\
    (forall (guard : Pred) (safe : SafeOblig) (x_bad : Nat),
      safe x_bad = false ->
      Not (InRegime guard safe Regime.uncondProven) /\
      Not (classifyRegime guard safe = Regime.uncondProven) /\
      (forall bound, x_bad < bound ->
        Not (classifyRegimeBounded bound guard safe = Regime.uncondProven))) := by
  have hDisj : forall (guard : Pred) (safe : SafeOblig) (r1 r2 : Regime),
      InRegime guard safe r1 -> InRegime guard safe r2 -> r1 = r2 := by
    intro guard safe r1 r2 hr1 hr2
    cases r1 <;> cases r2
    case uncondProven.uncondProven => rfl
    case uncondProven.guardedSafeBailout =>
      exact False.elim (hr2.1 hr1)
    case uncondProven.unprovenOpaque =>
      exact False.elim (hr2 (fun x _ => hr1 x))
    case guardedSafeBailout.uncondProven =>
      exact False.elim (hr1.1 hr2)
    case guardedSafeBailout.guardedSafeBailout => rfl
    case guardedSafeBailout.unprovenOpaque =>
      exact False.elim (hr2 hr1.2)
    case unprovenOpaque.uncondProven =>
      exact False.elim (hr1 (fun x _ => hr2 x))
    case unprovenOpaque.guardedSafeBailout =>
      exact False.elim (hr1 hr2.2)
    case unprovenOpaque.unprovenOpaque => rfl
  have hClass : forall (guard : Pred) (safe : SafeOblig),
      InRegime guard safe (classifyRegime guard safe) := by
    intro guard safe
    unfold classifyRegime
    split
    . next hUncond => exact hUncond
    . next hNotUncond =>
      split
      . next hGuarded => exact And.intro hNotUncond hGuarded
      . next hNotGuarded => exact hNotGuarded
  refine And.intro ?_ (And.intro hDisj ?_)
  . intro guard safe
    refine And.intro (hClass guard safe) ?_
    intro r hr
    exact hDisj guard safe r (classifyRegime guard safe) hr (hClass guard safe)
  . intro guard safe x_bad hBad
    have hNotUncond : Not (InRegime guard safe Regime.uncondProven) := by
      intro hAll
      have hT := hAll x_bad
      rw [hT] at hBad
      cases hBad
    refine And.intro hNotUncond (And.intro ?_ ?_)
    . intro hEq
      have hIn := hClass guard safe
      rw [hEq] at hIn
      exact hNotUncond hIn
    . intro bound hLt
      unfold classifyRegimeBounded
      have hAllFalse : allBelow bound safe = false :=
        allBelow_false_of_witness bound safe x_bad hLt hBad
      simp only [hAllFalse, Bool.false_eq_true, ite_false]
      by_cases hG : allBelow bound (fun x => !guard x || safe x) = true
      . simp [hG]
      . simp [hG]

-- ============================================================================
-- 4. Concrete Machine-Encoded Rust Safety Obligations & Instantiations
-- ============================================================================

/-- Low 32-bit lane extracted from machine input `x : Nat`. -/
def lo32 (x : Nat) : Nat := x % 4294967296

/-- High 32-bit lane extracted from machine input `x : Nat`. -/
def hi32 (x : Nat) : Nat := (x / 4294967296) % 4294967296

/-- Pack two 32-bit fields `(lo, hi)` into a single `Nat` carrier. -/
def packU32Pair (lo hi : Nat) : Nat :=
  (lo % 4294967296) + (hi % 4294967296) * 4294967296

/-- Two's-complement `i32` interpretation of a 32-bit unsigned lane. -/
def u32ToI32 (u : Nat) : Int :=
  if u < 2147483648 then (u : Int) else (u : Int) - 4294967296

-- 4a. Slice Bounds (`idx < len`): lo32 = idx, hi32 = len
def sliceBoundsGuard : Pred := fun x => decide (lo32 x < hi32 x)
def sliceBoundsSafe : SafeOblig := fun x => decide (lo32 x < hi32 x)
def sliceBoundsFast : FastSem := fun x => (lo32 x * 3 + hi32 x) % 4294967296
def sliceBoundsBail : BailSem := fun x => 1001 + (lo32 x - hi32 x)

-- 4b. Cursor Bounds (`cur <= end`): lo32 = cur, hi32 = end
def cursorGuard : Pred := fun x => decide (lo32 x <= hi32 x)
def cursorSafe : SafeOblig := fun x => decide (lo32 x <= hi32 x)
def cursorFast : FastSem := fun x => hi32 x - lo32 x
def cursorBail : BailSem := fun _ => 1002

-- 4c. Non-Zero Divisor (`d != 0`): lo32 = num, hi32 = d
def divNonZeroGuard : Pred := fun x => decide (hi32 x != 0)
def divNonZeroSafe : SafeOblig := fun x => decide (hi32 x != 0)
def divNonZeroFast : FastSem := fun x => lo32 x / hi32 x
def divNonZeroBail : BailSem := fun _ => 1003

-- 4d. Signed `i32` Subtraction No-Overflow (`-2^31 <= a - b <= 2^31 - 1`)
def subNoOverflowGuard : Pred := fun x =>
  let diff := u32ToI32 (lo32 x) - u32ToI32 (hi32 x)
  decide (-2147483648 <= diff) && decide (diff <= 2147483647)

def subNoOverflowSafe : SafeOblig := subNoOverflowGuard
def subNoOverflowFast : FastSem := fun x => (lo32 x + 4294967296 - hi32 x) % 4294967296
def subNoOverflowBail : BailSem := fun _ => 1004

/-- Concrete Regime I helper (`maskAndShiftSafe`): unconditionally safe 32-bit
    bit-mask + shift with zero traps for all `x : Nat`. -/
def maskAndShiftSafe : SafeOblig := fun _ => true
def maskAndShiftFast : FastSem := fun x => (lo32 x % 256) * 4

/-- Concrete instantiations of `guarded_never_traps` and
    `guarded_weak_commute_on_safe_domain` for ALL 4 Rust-style obligations,
    plus their composed conjunction `andGuard sliceBoundsGuard divNonZeroGuard`,
    plus Regime I embedding for `maskAndShiftSafe`, plus Regime II non-inflation. -/
theorem concrete_rust_obligations_sound :
    (forall x,
      (execGuarded sliceBoundsGuard sliceBoundsSafe sliceBoundsFast sliceBoundsBail x !=
        ExecResult.trap_ub) = true) /\
    (forall x,
      (execGuarded cursorGuard cursorSafe cursorFast cursorBail x !=
        ExecResult.trap_ub) = true) /\
    (forall x,
      (execGuarded divNonZeroGuard divNonZeroSafe divNonZeroFast divNonZeroBail x !=
        ExecResult.trap_ub) = true) /\
    (forall x,
      (execGuarded subNoOverflowGuard subNoOverflowSafe subNoOverflowFast subNoOverflowBail x !=
        ExecResult.trap_ub) = true) /\
    (forall x,
      (execGuarded (andGuard sliceBoundsGuard divNonZeroGuard)
        (andGuard sliceBoundsSafe divNonZeroSafe) sliceBoundsFast sliceBoundsBail x !=
        ExecResult.trap_ub) = true) /\
    (forall x, sliceBoundsGuard x = true ->
      execGuarded sliceBoundsGuard sliceBoundsSafe sliceBoundsFast sliceBoundsBail x =
      execRaw sliceBoundsSafe sliceBoundsFast x) /\
    (forall x, cursorGuard x = true ->
      execGuarded cursorGuard cursorSafe cursorFast cursorBail x =
      execRaw cursorSafe cursorFast x) /\
    (forall x, divNonZeroGuard x = true ->
      execGuarded divNonZeroGuard divNonZeroSafe divNonZeroFast divNonZeroBail x =
      execRaw divNonZeroSafe divNonZeroFast x) /\
    (forall x, subNoOverflowGuard x = true ->
      execGuarded subNoOverflowGuard subNoOverflowSafe subNoOverflowFast subNoOverflowBail x =
      execRaw subNoOverflowSafe subNoOverflowFast x) /\
    (forall x,
      execGuarded (fun _ => true) maskAndShiftSafe maskAndShiftFast (fun _ => 0) x =
      ExecResult.ok (maskAndShiftFast x)) /\
    (classifyRegime sliceBoundsGuard sliceBoundsSafe = Regime.guardedSafeBailout) /\
    (classifyRegime cursorGuard cursorSafe = Regime.guardedSafeBailout) /\
    (classifyRegime divNonZeroGuard divNonZeroSafe = Regime.guardedSafeBailout) /\
    (classifyRegime subNoOverflowGuard subNoOverflowSafe = Regime.guardedSafeBailout) /\
    (classifyRegime (fun _ => true) maskAndShiftSafe = Regime.uncondProven) := by
  have hSlice : forall x, sliceBoundsGuard x = true -> sliceBoundsSafe x = true := fun _ h => h
  have hCur : forall x, cursorGuard x = true -> cursorSafe x = true := fun _ h => h
  have hDiv : forall x, divNonZeroGuard x = true -> divNonZeroSafe x = true := fun _ h => h
  have hSub : forall x, subNoOverflowGuard x = true -> subNoOverflowSafe x = true := fun _ h => h
  have hClass := tri_regime_partition_disjoint.1
  have hAnti := tri_regime_partition_disjoint.2.2
  refine And.intro (guarded_never_traps _ _ _ _ hSlice)
    (And.intro (guarded_never_traps _ _ _ _ hCur)
    (And.intro (guarded_never_traps _ _ _ _ hDiv)
    (And.intro (guarded_never_traps _ _ _ _ hSub)
    (And.intro ?_
    (And.intro ?_ (And.intro ?_ (And.intro ?_ (And.intro ?_
    (And.intro ?_ (And.intro ?_ (And.intro ?_ (And.intro ?_ (And.intro ?_ ?_)))))))))))))
  . exact (conjunction_guard_commutes_and_assoc.2.2.2
      sliceBoundsGuard divNonZeroGuard sliceBoundsSafe divNonZeroSafe
      sliceBoundsFast sliceBoundsBail hSlice hDiv).2.1
  . intro x hx
    exact guarded_weak_commute_on_safe_domain
      sliceBoundsGuard sliceBoundsSafe sliceBoundsFast sliceBoundsBail x hx (hSlice x hx)
  . intro x hx
    exact guarded_weak_commute_on_safe_domain
      cursorGuard cursorSafe cursorFast cursorBail x hx (hCur x hx)
  . intro x hx
    exact guarded_weak_commute_on_safe_domain
      divNonZeroGuard divNonZeroSafe divNonZeroFast divNonZeroBail x hx (hDiv x hx)
  . intro x hx
    exact guarded_weak_commute_on_safe_domain
      subNoOverflowGuard subNoOverflowSafe subNoOverflowFast subNoOverflowBail x hx (hSub x hx)
  . exact guarded_refines_uncond_when_tautology
      maskAndShiftSafe maskAndShiftFast (fun _ => 0) (fun _ => rfl)
  . have hBad : sliceBoundsSafe 0 = false := by decide
    have hReg : InRegime sliceBoundsGuard sliceBoundsSafe Regime.guardedSafeBailout :=
      And.intro (fun h => by have hz := h 0; rw [hz] at hBad; cases hBad) hSlice
    exact (hClass sliceBoundsGuard sliceBoundsSafe).2 Regime.guardedSafeBailout hReg |>.symm
  . have hBad : cursorSafe 1 = false := by decide
    have hReg : InRegime cursorGuard cursorSafe Regime.guardedSafeBailout :=
      And.intro (fun h => by have hz := h 1; rw [hz] at hBad; cases hBad) hCur
    exact (hClass cursorGuard cursorSafe).2 Regime.guardedSafeBailout hReg |>.symm
  . have hBad : divNonZeroSafe 0 = false := by decide
    have hReg : InRegime divNonZeroGuard divNonZeroSafe Regime.guardedSafeBailout :=
      And.intro (fun h => by have hz := h 0; rw [hz] at hBad; cases hBad) hDiv
    exact (hClass divNonZeroGuard divNonZeroSafe).2 Regime.guardedSafeBailout hReg |>.symm
  . have hBad : subNoOverflowSafe 0x0000000180000000 = false := by decide
    have hReg : InRegime subNoOverflowGuard subNoOverflowSafe Regime.guardedSafeBailout :=
      And.intro (fun h => by have hz := h 0x0000000180000000; rw [hz] at hBad; cases hBad) hSub
    exact (hClass subNoOverflowGuard subNoOverflowSafe).2 Regime.guardedSafeBailout hReg |>.symm
  . have hReg : InRegime (fun _ => true) maskAndShiftSafe Regime.uncondProven :=
      fun _ => rfl
    exact (hClass (fun _ => true) maskAndShiftSafe).2 Regime.uncondProven hReg |>.symm

-- ============================================================================
-- 5. Paired Negative-Knockout & Concrete SplitMix64 Counterfactual Theorems
-- ============================================================================

/-- Theorem 6 (`knockout_weakened_guard_traps`):
    Anti-vacuity negative knockout: weakening `sliceBoundsGuard` (`idx < len`)
    to off-by-one `cursorGuard` (`idx <= len`) accepts the boundary witness
    `x_witness = packU32Pair 4 4` (`idx = 4, len = 4`), causing `execGuarded`
    to evaluate directly to `ExecResult.trap_ub`!
    Also proves `classifyRegime cursorGuard sliceBoundsSafe = Regime.unprovenOpaque`. -/
theorem knockout_weakened_guard_traps :
    let guard_weak : Pred := cursorGuard
    let safe : SafeOblig := sliceBoundsSafe
    let x_witness : Nat := packU32Pair 4 4
    guard_weak x_witness = true /\
    safe x_witness = false /\
    execGuarded guard_weak safe sliceBoundsFast sliceBoundsBail x_witness = ExecResult.trap_ub /\
    classifyRegime guard_weak safe = Regime.unprovenOpaque := by
  refine And.intro ?_ (And.intro ?_ (And.intro ?_ ?_))
  . decide
  . decide
  . decide
  . have hG : cursorGuard (packU32Pair 4 4) = true := by decide
    have hS : sliceBoundsSafe (packU32Pair 4 4) = false := by decide
    have hOpaque : InRegime cursorGuard sliceBoundsSafe Regime.unprovenOpaque := by
      intro hDisch
      have hTrue := hDisch (packU32Pair 4 4) hG
      rw [hTrue] at hS
      cases hS
    exact (tri_regime_partition_disjoint.1 cursorGuard sliceBoundsSafe).2
      Regime.unprovenOpaque hOpaque |>.symm

/-- Theorem 7 (`counterfactual_guarded_s1_ne_s2`):
    Anti-degeneracy SplitMix64-inspired concrete witness check:
    - `x1 = packU32Pair 0x7F4A7C15 0x9E3779B9` (`idx < len`, safe fast-path 1)
    - `x2 = packU32Pair 0x243F6A88 0x85A308D3` (`idx < len`, safe fast-path 2)
    - `x_ok = x1`, `x_bail = packU32Pair 0x9E3779B9 0x7F4A7C15` (`idx >= len`, bailout)
    Proves:
    1. `x1 != x2` and `execGuarded ... x1 != execGuarded ... x2` (fast-path sensitivity)
    2. `execGuarded ... x_ok != execGuarded ... x_bail` (fast-vs-bailout non-degeneracy)
    3. All three concrete executions avoid `ExecResult.trap_ub`! -/
theorem counterfactual_guarded_s1_ne_s2 :
    let guard : Pred := sliceBoundsGuard
    let safe : SafeOblig := sliceBoundsSafe
    let fast : FastSem := sliceBoundsFast
    let bail : BailSem := sliceBoundsBail
    let x1 : Nat := packU32Pair 0x7F4A7C15 0x9E3779B9
    let x2 : Nat := packU32Pair 0x243F6A88 0x85A308D3
    let x_ok : Nat := x1
    let x_bail : Nat := packU32Pair 0x9E3779B9 0x7F4A7C15
    (x1 != x2) = true /\
    (execGuarded guard safe fast bail x1 != execGuarded guard safe fast bail x2) = true /\
    (execGuarded guard safe fast bail x_ok != execGuarded guard safe fast bail x_bail) = true /\
    (execGuarded guard safe fast bail x1 != ExecResult.trap_ub) = true /\
    (execGuarded guard safe fast bail x2 != ExecResult.trap_ub) = true /\
    (execGuarded guard safe fast bail x_bail != ExecResult.trap_ub) = true := by
  refine And.intro ?_ (And.intro ?_ (And.intro ?_ (And.intro ?_ (And.intro ?_ ?_)))) <;> decide

end ZeroGuardedBailoutSpec
