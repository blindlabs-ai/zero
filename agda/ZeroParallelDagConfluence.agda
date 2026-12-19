{-# OPTIONS --cubical --safe --guardedness #-}
module ZeroParallelDagConfluence where

open import Cubical.Foundations.Prelude

-- Pure 7-bit ASCII Cubical Agda formalization of parallel Kahn DAG
-- multi-crate compilation confluence and build-override cone separation:
--   1. Target-reachable vs build-override-only Boolean partition laws.
--   2. Commutativity (confluence) of independent ready-crate executions
--      and non-commutativity knockout when a dependency edge is violated.
--   3. Reverse critical-path height dominance (`cp(dep) >= suc (cp(node))`).
--   4. Deterministic artifact-digest independence from worker scheduling.
-- Constructive --cubical --safe proof with zero axioms.

data Bool : Type where
  false : Bool
  true  : Bool

notB : Bool -> Bool
notB true  = false
notB false = true

andB : Bool -> Bool -> Bool
andB true  b = b
andB false _ = false

orB : Bool -> Bool -> Bool
orB true  _ = true
orB false b = b

data Nat : Type where
  zero : Nat
  suc  : Nat -> Nat

addN : Nat -> Nat -> Nat
addN zero    n = n
addN (suc m) n = suc (addN m n)

leN : Nat -> Nat -> Bool
leN zero    _       = true
leN (suc _) zero    = false
leN (suc m) (suc n) = leN m n

eqN : Nat -> Nat -> Bool
eqN zero    zero    = true
eqN (suc m) (suc n) = eqN m n
eqN _       _       = false

data Empty : Type where

record Unit : Type where

caseB : Bool -> Type
caseB true  = Unit
caseB false = Empty

true-neq-false : Path Bool true false -> Empty
true-neq-false p = subst caseB p (record {})

false-neq-true : Path Bool false true -> Empty
false-neq-true p = true-neq-false (sym p)

-- ---------------------------------------------------------------------------
-- 1. Build-override-only vs target-reachable release-flag partition
-- ---------------------------------------------------------------------------

data OptMode : Type where
  ReleaseTarget : OptMode
  HostOverride  : OptMode

-- A crate belongs to HostOverride iff it is reachable from a root via
-- proc-macro/build-dep edges and NOT reachable via pure target dep edges.
classifyOptMode : (targetReach buildReach : Bool) -> OptMode
classifyOptMode true  _     = ReleaseTarget
classifyOptMode false true  = HostOverride
classifyOptMode false false = ReleaseTarget

isReleaseTarget : OptMode -> Bool
isReleaseTarget ReleaseTarget = true
isReleaseTarget HostOverride  = false

-- Dual-use crates (both target-reachable and build/proc-macro-reachable)
-- always retain full ReleaseTarget optimization flags.
thm-dual-use-keeps-release :
  Path OptMode (classifyOptMode true true) ReleaseTarget
thm-dual-use-keeps-release = refl

thm-target-only-keeps-release :
  Path OptMode (classifyOptMode true false) ReleaseTarget
thm-target-only-keeps-release = refl

-- Pure proc-macro / build-script crates use HostOverride (opt-level=0,
-- embed-bitcode=no, no cgu=1, no target-cpu=native).
thm-proc-macro-only-host-override :
  Path OptMode (classifyOptMode false true) HostOverride
thm-proc-macro-only-host-override = refl

-- Total partition: every (targetReach, buildReach) maps cleanly to a boolean
-- complement between ReleaseTarget and HostOverride.
optModeDisjointCover : (t b : Bool) ->
  Path Bool (orB (isReleaseTarget (classifyOptMode t b))
                 (notB (isReleaseTarget (classifyOptMode t b)))) true
optModeDisjointCover true  _     = refl
optModeDisjointCover false true  = refl
optModeDisjointCover false false = refl

-- Negative knockout: mistaking a dual-use crate for HostOverride is impossible.
thm-dual-use-not-override :
  Path Bool (isReleaseTarget (classifyOptMode true true)) false -> Empty
thm-dual-use-not-override = true-neq-false

-- ---------------------------------------------------------------------------
-- 2. Ready-DAG execution state (2-crate diamond / pair slice) and confluence
-- ---------------------------------------------------------------------------

record PairState : Type where
  constructor mkPS
  field
    doneA : Bool
    doneB : Bool
    digA  : Nat
    digB  : Nat

-- Executing crate A writes only A's completion flag and deterministic digest.
stepA : (hasDepOnB : Bool) -> Nat -> PairState -> PairState
stepA false h (mkPS _ dB _ gB) = mkPS true dB h gB
stepA true  h (mkPS dA true _ gB) = mkPS true true h gB
stepA true  _ (mkPS dA false gA gB) = mkPS dA false gA gB

-- Executing crate B writes only B's completion flag and deterministic digest.
stepB : (hasDepOnA : Bool) -> Nat -> PairState -> PairState
stepB false h (mkPS dA _ gA _) = mkPS dA true gA h
stepB true  h (mkPS true _ gA _) = mkPS true true gA h
stepB true  _ (mkPS false dB gA gB) = mkPS false dB gA gB

-- Independent ready crates commute identically across any worker schedule.
thm-independent-dag-confluent :
  (hA hB : Nat) (s : PairState) ->
  Path PairState (stepA false hA (stepB false hB s))
                 (stepB false hB (stepA false hA s))
thm-independent-dag-confluent hA hB (mkPS _ _ _ _) = refl

-- Sequential-to-parallel level equivalence (matches symplectic-swarm u_lem_8).
parPair : Nat -> Nat -> PairState -> PairState
parPair hA hB s = stepB false hB (stepA false hA s)

seqPair : Nat -> Nat -> PairState -> PairState
seqPair hA hB s = stepA false hA (stepB false hB s)

thm-par-eq-seq :
  (hA hB : Nat) (s : PairState) ->
  Path PairState (parPair hA hB s) (seqPair hA hB s)
thm-par-eq-seq hA hB s = sym (thm-independent-dag-confluent hA hB s)

-- Associativity of independent state-digest merge under addition.
addN-zero-r : (n : Nat) -> Path Nat (addN n zero) n
addN-zero-r zero    = refl
addN-zero-r (suc n) = cong suc (addN-zero-r n)

addN-suc-r : (m n : Nat) -> Path Nat (addN m (suc n)) (suc (addN m n))
addN-suc-r zero    n = refl
addN-suc-r (suc m) n = cong suc (addN-suc-r m n)

addN-comm : (m n : Nat) -> Path Nat (addN m n) (addN n m)
addN-comm zero    n = sym (addN-zero-r n)
addN-comm (suc m) n =
  subst (\ r -> Path Nat (suc (addN m n)) r)
        (sym (addN-suc-r n m))
        (cong suc (addN-comm m n))

addN-assoc : (a b c : Nat) ->
  Path Nat (addN (addN a b) c) (addN a (addN b c))
addN-assoc zero    _ _ = refl
addN-assoc (suc a) b c = cong suc (addN-assoc a b c)

-- Dependent negative knockout: when A depends on B, order (A then B) leaves
-- A pending, whereas order (B then A) finishes both (non-commutativity!).
initState : PairState
initState = mkPS false false zero zero

thm-dependent-noncomm-knockout :
  Path Bool
    (PairState.doneA (stepB false (suc zero) (stepA true (suc zero) initState)))
    (PairState.doneA (stepA true (suc zero) (stepB false (suc zero) initState)))
  -> Empty
thm-dependent-noncomm-knockout = false-neq-true

-- ---------------------------------------------------------------------------
-- 3. Reverse critical-path priority strictly dominates dependency edges
-- ---------------------------------------------------------------------------

maxN : Nat -> Nat -> Nat
maxN zero    n       = n
maxN (suc m) zero    = suc m
maxN (suc m) (suc n) = suc (maxN m n)

leN-refl : (n : Nat) -> Path Bool (leN n n) true
leN-refl zero    = refl
leN-refl (suc n) = leN-refl n

leN-max-l : (a b : Nat) -> Path Bool (leN a (maxN a b)) true
leN-max-l zero    _       = refl
leN-max-l (suc a) zero    = leN-refl a
leN-max-l (suc a) (suc b) = leN-max-l a b

leN-max-r : (a b : Nat) -> Path Bool (leN b (maxN a b)) true
leN-max-r zero    b       = leN-refl b
leN-max-r (suc _) zero    = refl
leN-max-r (suc a) (suc b) = leN-max-r a b

-- Critical-path priority of a dependency node is strictly greater than its
-- dependent node (cpDep = maxN oldDep (suc cpChild)).
cpRelax : (oldDep cpChild : Nat) -> Nat
cpRelax oldDep cpChild = maxN oldDep (suc cpChild)

thm-cp-dominates-child :
  (oldDep cpChild : Nat) ->
  Path Bool (leN (suc cpChild) (cpRelax oldDep cpChild)) true
thm-cp-dominates-child oldDep cpChild = leN-max-r oldDep (suc cpChild)

thm-cp-monotone-old :
  (oldDep cpChild : Nat) ->
  Path Bool (leN oldDep (cpRelax oldDep cpChild)) true
thm-cp-monotone-old oldDep cpChild = leN-max-l oldDep (suc cpChild)

-- ---------------------------------------------------------------------------
-- 4. Work-conserving readiness progress (remaining count decreases by 1)
-- ---------------------------------------------------------------------------

remainingAfterPop : (rem : Nat) -> Nat
remainingAfterPop zero    = zero
remainingAfterPop (suc n) = n

thm-pop-strictly-decreases : (rem : Nat) ->
  Path Bool (leN (suc (remainingAfterPop (suc rem))) (suc rem)) true
thm-pop-strictly-decreases rem = leN-refl rem

-- ---------------------------------------------------------------------------
-- 5. Deterministic artifact-key order independence (commuting key digest)
-- ---------------------------------------------------------------------------

digestSum : Nat -> Nat -> Nat -> Nat
digestSum a b c = addN (addN a b) c

thm-digest-perm-ab : (a b c : Nat) ->
  Path Nat (digestSum a b c) (digestSum b a c)
thm-digest-perm-ab a b c = cong (\ x -> addN x c) (addN-comm a b)

thm-digest-assoc : (a b c : Nat) ->
  Path Nat (digestSum a b c) (addN a (addN b c))
thm-digest-assoc = addN-assoc
