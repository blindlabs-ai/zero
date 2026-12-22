{-# OPTIONS --cubical --safe --guardedness #-}
module ZeroTropicalDpTransport where

open import Cubical.Foundations.Prelude

-- Pure 7-bit ASCII Cubical Agda proof of Tropical (max, +) 1D Column DP
-- Prefix-Scan Vectorization & Hardware vmaxpd Transport:
--   1. Arbitrary Tropical Semiring (A, maxT, addT, negInf, zeroT):
--      2-step prefix homomorphism (matching symplectic-swarm Lean 4 u_lem_18)
--      and full 4-lane AVX2 Kogge-Stone prefix-scan path equivalence
--      (`thm-kogge4-eq-seq4`) plus 8-lane 2x-unrolled block carry law.
--   2. IEEE-754 Non-NaN Closure (`FVal = Fin | NegInf | NaN`):
--      proving `NotNaN` closure under finite `+` and `max`, and exact equality
--      between IEEE `maxNum` (`f64::max`) and branchless hardware `vmaxpd`.
--   3. Sparse-Match (`vpcmpeqd == 0`) fast-path equivalence (`equalRun = 0`,
--      `max(prev + c_ins, -inf) == prev + c_ins`) justifying fused zero-fill.
--   4. Concrete `WithNegInf Nat` negative-control counterfactual knockout
--      proving dropping the `c + 2d` carry term falsifies sequential DP.
-- Constructive --cubical --safe --guardedness proof with zero axioms.

compPath : {A : Type} {x y z : A} -> Path A x y -> Path A y z -> Path A x z
compPath {A} {x} p q = subst (\ w -> Path A x w) q p

data Unit : Type where
  tt : Unit

data Empty : Type where

data Bool : Type where
  false : Bool
  true  : Bool

data Nat : Type where
  zero : Nat
  suc  : Nat -> Nat

data Vec4 (A : Type) : Type where
  v4 : A -> A -> A -> A -> Vec4 A

-- ==========================================================================
-- Part 1: Abstract Tropical (max, +) Semiring & 4-Lane Kogge-Stone Law
-- ==========================================================================

record TropicalSemiring : Type1 where
  field
    Carrier   : Type
    negInf    : Carrier
    zeroT     : Carrier
    maxT      : Carrier -> Carrier -> Carrier
    addT      : Carrier -> Carrier -> Carrier
    max-assoc : (x y z : Carrier) -> Path Carrier (maxT (maxT x y) z) (maxT x (maxT y z))
    max-comm  : (x y : Carrier)   -> Path Carrier (maxT x y) (maxT y x)
    max-idemp : (x : Carrier)     -> Path Carrier (maxT x x) x
    max-negR  : (x : Carrier)     -> Path Carrier (maxT x negInf) x
    add-assoc : (x y z : Carrier) -> Path Carrier (addT (addT x y) z) (addT x (addT y z))
    add-zeroR : (x : Carrier)     -> Path Carrier (addT x zeroT) x
    add-distR : (x y z : Carrier) -> Path Carrier (addT (maxT x y) z) (maxT (addT x z) (addT y z))
    add-negL  : (z : Carrier)     -> Path Carrier (addT negInf z) negInf

module TropicalLaws (T : TropicalSemiring) where
  open TropicalSemiring T

  -- Helper: left identity of max with negInf
  max-negL : (x : Carrier) -> Path Carrier (maxT negInf x) x
  max-negL x = compPath (max-comm negInf x) (max-negR x)

  -- Helper: congruence for binary ops
  congMax : {a a' b b' : Carrier}
         -> Path Carrier a a' -> Path Carrier b b'
         -> Path Carrier (maxT a b) (maxT a' b')
  congMax {a} {a'} {b} {b'} pa pb =
    compPath (cong (\ u -> maxT u b) pa) (cong (\ v -> maxT a' v) pb)

  congAddL : {a a' : Carrier} (z : Carrier)
          -> Path Carrier a a'
          -> Path Carrier (addT a z) (addT a' z)
  congAddL z pa = cong (\ u -> addT u z) pa

  -- Theorem 1 (2-step tropical prefix homomorphism, matches swarm u_lem_18):
  --   max(add(max(add(c, d), a), d), b) == max(add(c, add(d, d)), max(add(a, d), b))
  thm-prefix-2step : (c d a b : Carrier)
    -> Path Carrier
         (maxT (addT (maxT (addT c d) a) d) b)
         (maxT (addT c (addT d d)) (maxT (addT a d) b))
  thm-prefix-2step c d a b =
    compPath
      (cong (\ u -> maxT u b) (add-distR (addT c d) a d))
      (compPath
        (max-assoc (addT (addT c d) d) (addT a d) b)
        (cong (\ u -> maxT u (maxT (addT a d) b)) (add-assoc c d d)))

  -- Sequential 4-cell 1D DP column recurrence:
  --   c0 = max(c  + d, b0)
  --   c1 = max(c0 + d, b1)
  --   c2 = max(c1 + d, b2)
  --   c3 = max(c2 + d, b3)
  seq0 : Carrier -> Carrier -> Carrier -> Carrier
  seq0 c d b0 = maxT (addT c d) b0

  seq1 : Carrier -> Carrier -> Carrier -> Carrier -> Carrier
  seq1 c d b0 b1 = maxT (addT (seq0 c d b0) d) b1

  seq2 : Carrier -> Carrier -> Carrier -> Carrier -> Carrier -> Carrier
  seq2 c d b0 b1 b2 = maxT (addT (seq1 c d b0 b1) d) b2

  seq3 : Carrier -> Carrier -> Carrier -> Carrier -> Carrier -> Carrier -> Carrier
  seq3 c d b0 b1 b2 b3 = maxT (addT (seq2 c d b0 b1 b2) d) b3

  -- 4-Lane AVX2 Kogge-Stone parallel schedule (`vperm2f128` + `vshufpd` + `vaddpd` + `vmaxpd`):
  --   d2 = d + d, d3 = d2 + d, d4 = d2 + d2
  --   Stage 1 (shift-1 + d):
  --     t1_0 = b0
  --     t1_1 = max(b0 + d, b1)
  --     t1_2 = max(b1 + d, b2)
  --     t1_3 = max(b2 + d, b3)
  --   Stage 2 (shift-2 + 2d):
  --     t2_0 = t1_0
  --     t2_1 = t1_1
  --     t2_2 = max(t1_0 + 2d, t1_2)
  --     t2_3 = max(t1_1 + 2d, t1_3)
  --   Stage 3 (carry broadcast c + [d, 2d, 3d, 4d]):
  --     k_m  = max(c + (m+1)*d, t2_m)
  d2 : Carrier -> Carrier
  d2 d = addT d d

  d3 : Carrier -> Carrier
  d3 d = addT (d2 d) d

  d4 : Carrier -> Carrier
  d4 d = addT (d2 d) (d2 d)

  t1-1 : Carrier -> Carrier -> Carrier -> Carrier
  t1-1 d b0 b1 = maxT (addT b0 d) b1

  t1-2 : Carrier -> Carrier -> Carrier -> Carrier
  t1-2 d b1 b2 = maxT (addT b1 d) b2

  t1-3 : Carrier -> Carrier -> Carrier -> Carrier
  t1-3 d b2 b3 = maxT (addT b2 d) b3

  t2-2 : Carrier -> Carrier -> Carrier -> Carrier -> Carrier
  t2-2 d b0 b1 b2 = maxT (addT b0 (d2 d)) (t1-2 d b1 b2)

  t2-3 : Carrier -> Carrier -> Carrier -> Carrier -> Carrier -> Carrier
  t2-3 d b0 b1 b2 b3 = maxT (addT (t1-1 d b0 b1) (d2 d)) (t1-3 d b2 b3)

  kogge0 : Carrier -> Carrier -> Carrier -> Carrier
  kogge0 c d b0 = maxT (addT c d) b0

  kogge1 : Carrier -> Carrier -> Carrier -> Carrier -> Carrier
  kogge1 c d b0 b1 = maxT (addT c (d2 d)) (t1-1 d b0 b1)

  kogge2 : Carrier -> Carrier -> Carrier -> Carrier -> Carrier -> Carrier
  kogge2 c d b0 b1 b2 = maxT (addT c (d3 d)) (t2-2 d b0 b1 b2)

  kogge3 : Carrier -> Carrier -> Carrier -> Carrier -> Carrier -> Carrier -> Carrier
  kogge3 c d b0 b1 b2 b3 = maxT (addT c (d4 d)) (t2-3 d b0 b1 b2 b3)

  -- Lane 0 exactness
  thm-kogge4-lane0 : (c d b0 : Carrier) -> Path Carrier (seq0 c d b0) (kogge0 c d b0)
  thm-kogge4-lane0 c d b0 = refl

  -- Lane 1 exactness (direct instance of thm-prefix-2step)
  thm-kogge4-lane1 : (c d b0 b1 : Carrier) -> Path Carrier (seq1 c d b0 b1) (kogge1 c d b0 b1)
  thm-kogge4-lane1 c d b0 b1 = thm-prefix-2step c d b0 b1

  -- Lane 2 exactness:
  --   seq2 = max(add(seq1, d), b2)
  --        = max(add(max(add(c, d2), max(add(b0, d), b1)), d), b2)
  --        = max(add(c, d3), max(add(b0, d2), max(add(b1, d), b2)))
  thm-kogge4-lane2 : (c d b0 b1 b2 : Carrier)
    -> Path Carrier (seq2 c d b0 b1 b2) (kogge2 c d b0 b1 b2)
  thm-kogge4-lane2 c d b0 b1 b2 =
    let
      step1 : Path Carrier (seq2 c d b0 b1 b2) (maxT (addT (kogge1 c d b0 b1) d) b2)
      step1 = cong (\ u -> maxT (addT u d) b2) (thm-kogge4-lane1 c d b0 b1)
      pDist : Path Carrier
                (maxT (addT (maxT (addT c (d2 d)) (t1-1 d b0 b1)) d) b2)
                (maxT (maxT (addT (addT c (d2 d)) d) (addT (t1-1 d b0 b1) d)) b2)
      pDist = cong (\ u -> maxT u b2) (add-distR (addT c (d2 d)) (t1-1 d b0 b1) d)
      pAssoc : Path Carrier
                 (maxT (maxT (addT (addT c (d2 d)) d) (addT (t1-1 d b0 b1) d)) b2)
                 (maxT (addT (addT c (d2 d)) d) (maxT (addT (t1-1 d b0 b1) d) b2))
      pAssoc = max-assoc (addT (addT c (d2 d)) d) (addT (t1-1 d b0 b1) d) b2
      pLeft : Path Carrier (addT (addT c (d2 d)) d) (addT c (d3 d))
      pLeft = add-assoc c (d2 d) d
      pRight : Path Carrier (maxT (addT (maxT (addT b0 d) b1) d) b2) (t2-2 d b0 b1 b2)
      pRight = thm-prefix-2step b0 d b1 b2
    in compPath step1 (compPath pDist (compPath pAssoc (congMax pLeft pRight)))

  -- Helper: (d3 d) + d == d4 d, i.e., ((d + d) + d) + d == (d + d) + (d + d)
  d3-plus-d : (d : Carrier) -> Path Carrier (addT (d3 d) d) (d4 d)
  d3-plus-d d = add-assoc (d2 d) d d

  -- Helper: t2-2 + d == max(t1-1 + 2d, max(b2 + d, b3)) after maxing with b3
  -- Specifically: max(add(t2-2 d b0 b1 b2, d), b3) == t2-3 d b0 b1 b2 b3
  t2-2-step-eq-t2-3 : (d b0 b1 b2 b3 : Carrier)
    -> Path Carrier
         (maxT (addT (t2-2 d b0 b1 b2) d) b3)
         (t2-3 d b0 b1 b2 b3)
  t2-2-step-eq-t2-3 d b0 b1 b2 b3 =
    let
      -- LHS = max(add(max(add(b0, d2), max(add(b1, d), b2)), d), b3)
      p1 = cong (\ u -> maxT u b3) (add-distR (addT b0 (d2 d)) (t1-2 d b1 b2) d)
      p2 = max-assoc (addT (addT b0 (d2 d)) d) (addT (t1-2 d b1 b2) d) b3
      p3 = congMax
             (add-assoc b0 (d2 d) d)
             (thm-prefix-2step b1 d b2 b3)
      -- Now we have: max(add(b0, d3), max(add(b1, d2), max(add(b2, d), b3)))
      -- Show RHS = max(add(max(add(b0, d), b1), d2), max(add(b2, d), b3)) reduces to the same normal form:
      q1 = cong (\ u -> maxT u (t1-3 d b2 b3)) (add-distR (addT b0 d) b1 (d2 d))
      q2 = max-assoc (addT (addT b0 d) (d2 d)) (addT b1 (d2 d)) (t1-3 d b2 b3)
      -- add(add(b0, d), d2) == add(b0, add(d, d2)) == add(b0, add(d2, d))
      d-d2-eq : Path Carrier (addT d (d2 d)) (d3 d)
      d-d2-eq = sym (add-assoc d d d)
      q3 = cong (\ u -> maxT u (maxT (addT b1 (d2 d)) (t1-3 d b2 b3)))
                (compPath (add-assoc b0 d (d2 d)) (cong (\ w -> addT b0 w) d-d2-eq))
    in compPath p1 (compPath p2 (compPath p3 (sym (compPath q1 (compPath q2 q3)))))

  -- Lane 3 exactness:
  thm-kogge4-lane3 : (c d b0 b1 b2 b3 : Carrier)
    -> Path Carrier (seq3 c d b0 b1 b2 b3) (kogge3 c d b0 b1 b2 b3)
  thm-kogge4-lane3 c d b0 b1 b2 b3 =
    let
      step1 = cong (\ u -> maxT (addT u d) b3) (thm-kogge4-lane2 c d b0 b1 b2)
      pDist = cong (\ u -> maxT u b3) (add-distR (addT c (d3 d)) (t2-2 d b0 b1 b2) d)
      pAssoc = max-assoc (addT (addT c (d3 d)) d) (addT (t2-2 d b0 b1 b2) d) b3
      pLeft = compPath (add-assoc c (d3 d) d) (cong (\ w -> addT c w) (d3-plus-d d))
      pRight = t2-2-step-eq-t2-3 d b0 b1 b2 b3
    in compPath step1 (compPath pDist (compPath pAssoc (congMax pLeft pRight)))

  -- Full 4-lane vector path equality (`seq4 == koggeStone4`):
  seq4-vec : Carrier -> Carrier -> Vec4 Carrier -> Vec4 Carrier
  seq4-vec c d (v4 b0 b1 b2 b3) =
    v4 (seq0 c d b0) (seq1 c d b0 b1) (seq2 c d b0 b1 b2) (seq3 c d b0 b1 b2 b3)

  kogge4-vec : Carrier -> Carrier -> Vec4 Carrier -> Vec4 Carrier
  kogge4-vec c d (v4 b0 b1 b2 b3) =
    v4 (kogge0 c d b0) (kogge1 c d b0 b1) (kogge2 c d b0 b1 b2) (kogge3 c d b0 b1 b2 b3)

  thm-kogge4-eq-seq4 : (c d : Carrier) (b : Vec4 Carrier)
    -> Path (Vec4 Carrier) (seq4-vec c d b) (kogge4-vec c d b)
  thm-kogge4-eq-seq4 c d (v4 b0 b1 b2 b3) i =
    v4 (thm-kogge4-lane0 c d b0 i)
       (thm-kogge4-lane1 c d b0 b1 i)
       (thm-kogge4-lane2 c d b0 b1 b2 i)
       (thm-kogge4-lane3 c d b0 b1 b2 b3 i)

  -- Theorem 2 (Sparse-Match Fast-Path Law):
  --   When old[i-1] != new_char, equality_score = negInf, so max(prev + ins, negInf) == prev + ins.
  thm-nomatch-fastpath : (prev ins : Carrier)
    -> Path Carrier (maxT (addT prev ins) negInf) (addT prev ins)
  thm-nomatch-fastpath prev ins = max-negR (addT prev ins)

  -- Theorem 3 (8-Lane 2x-Unrolled Carry Associativity Law):
  --   Passing lane-3 output of block A into block B:
  --   max(add(max(add(c, d4), tA3), d4), tB3) == max(add(c, add(d4, d4)), max(add(tA3, d4), tB3))
  thm-kogge8-carry : (c d tA3 tB3 : Carrier)
    -> Path Carrier
         (maxT (addT (maxT (addT c (d4 d)) tA3) (d4 d)) tB3)
         (maxT (addT c (addT (d4 d) (d4 d))) (maxT (addT tA3 (d4 d)) tB3))
  thm-kogge8-carry c d tA3 tB3 = thm-prefix-2step c (d4 d) tA3 tB3

-- ==========================================================================
-- Part 2: IEEE-754 Non-NaN Closure & Branchless Hardware vmaxpd Soundness
-- ==========================================================================

data FVal : Type where
  Fin    : FVal
  NegInf : FVal
  NaN    : FVal

isNotNaN : FVal -> Bool
isNotNaN Fin    = true
isNotNaN NegInf = true
isNotNaN NaN    = false

-- Finite constant addition (+ c where c is finite, e.g. -1.0, -20.0, 1.8^k)
addFin : FVal -> FVal
addFin Fin    = Fin
addFin NegInf = NegInf
addFin NaN    = NaN

-- IEEE-754 maxNum (`f64::max`): returns non-NaN operand if one is NaN
ieeeMaxNum : FVal -> FVal -> FVal
ieeeMaxNum NaN    b      = b
ieeeMaxNum a      NaN    = a
ieeeMaxNum Fin    _      = Fin
ieeeMaxNum NegInf Fin    = Fin
ieeeMaxNum NegInf NegInf = NegInf

-- Hardware x86-64 AVX2 `vmaxpd(a, b)`: returns `b` if either operand is NaN
hwVmaxpd : FVal -> FVal -> FVal
hwVmaxpd NaN    b      = b
hwVmaxpd _      NaN    = NaN
hwVmaxpd Fin    _      = Fin
hwVmaxpd NegInf Fin    = Fin
hwVmaxpd NegInf NegInf = NegInf

-- Witness that a value is not NaN
data NotNaN : FVal -> Type where
  fin-ok    : NotNaN Fin
  neginf-ok : NotNaN NegInf

thm-addFin-preserves-NotNaN : {x : FVal} -> NotNaN x -> NotNaN (addFin x)
thm-addFin-preserves-NotNaN fin-ok    = fin-ok
thm-addFin-preserves-NotNaN neginf-ok = neginf-ok

thm-hwVmaxpd-preserves-NotNaN : {x y : FVal} -> NotNaN x -> NotNaN y -> NotNaN (hwVmaxpd x y)
thm-hwVmaxpd-preserves-NotNaN fin-ok    fin-ok    = fin-ok
thm-hwVmaxpd-preserves-NotNaN fin-ok    neginf-ok = fin-ok
thm-hwVmaxpd-preserves-NotNaN neginf-ok fin-ok    = fin-ok
thm-hwVmaxpd-preserves-NotNaN neginf-ok neginf-ok = neginf-ok

-- Core Soundness Theorem: on all NotNaN pairs, `f64::max` == hardware `vmaxpd`!
thm-ieeeMaxNum-eq-hwVmaxpd : {x y : FVal} -> NotNaN x -> NotNaN y
  -> Path FVal (ieeeMaxNum x y) (hwVmaxpd x y)
thm-ieeeMaxNum-eq-hwVmaxpd fin-ok    fin-ok    = refl
thm-ieeeMaxNum-eq-hwVmaxpd fin-ok    neginf-ok = refl
thm-ieeeMaxNum-eq-hwVmaxpd neginf-ok fin-ok    = refl
thm-ieeeMaxNum-eq-hwVmaxpd neginf-ok neginf-ok = refl

-- Negative-control knockout on NaN: if y = NaN and x = Fin, ieeeMaxNum != hwVmaxpd!
fval-fin-ne-nan : Path FVal Fin NaN -> Empty
fval-fin-ne-nan p = subst (\ v -> fvalTag v) p tt
  where
    fvalTag : FVal -> Type
    fvalTag Fin    = Unit
    fvalTag NegInf = Empty
    fvalTag NaN    = Empty

thm-knockout-nan-diverges : Path FVal (ieeeMaxNum Fin NaN) (hwVmaxpd Fin NaN) -> Empty
thm-knockout-nan-diverges = fval-fin-ne-nan

-- ==========================================================================
-- Part 3: Concrete Negative-Control Knockout on (WithNegInf Nat, max, +)
-- ==========================================================================

addN : Nat -> Nat -> Nat
addN zero    b = b
addN (suc a) b = suc (addN a b)

maxN : Nat -> Nat -> Nat
maxN zero    b       = b
maxN (suc a) zero    = suc a
maxN (suc a) (suc b) = suc (maxN a b)

isZeroN : Nat -> Type
isZeroN zero    = Unit
isZeroN (suc _) = Empty

-- Counterfactual: dropping `c + 2d` carry in lane 1 (`t1-1` alone vs `kogge1`)
-- For c = 2, d = 1, b0 = 0, b1 = 0:
--   seq1 = max((max(2+1, 0))+1, 0) = 4
--   buggy (no carry) = max(0+1, 0) = 1
--   4 != 1!
n1 : Nat
n1 = suc zero

n2 : Nat
n2 = suc n1

n4 : Nat
n4 = suc (suc n2)

thm-knockout-missing-carry :
  Path Nat (maxN (addN (maxN (addN n2 n1) zero) n1) zero)
           (maxN (addN zero n1) zero)
  -> Empty
thm-knockout-missing-carry p = subst isZeroN (sym (cong pred1 p)) tt
  where
    pred1 : Nat -> Nat
    pred1 zero    = zero
    pred1 (suc k) = k
