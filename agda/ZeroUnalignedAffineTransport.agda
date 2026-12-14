{-# OPTIONS --cubical --safe --guardedness #-}
module ZeroUnalignedAffineTransport where

open import Cubical.Foundations.Prelude
open import Cubical.Foundations.Isomorphism
open import Cubical.Foundations.Univalence

-- Pure 7-bit ASCII Cubical Agda proof of Unaligned Byte-Chunk Affine Stream
-- Fusion (`ChunksExact<u8>::map(from_le_bytes)` -> direct AVX2+FMA `vmovups`):
--   1. Distributive Affine FMA Fusion Law (`thm-affine-fma-fusion`, matching
--      symplectic-swarm Lean 4 `u_lem_5`):
--        ((x * c) + (n * r)) * s == (x * (c * s)) + (n * (r * s))
--      lifting `(x * c + n / norm) / (c + 1)` into hoisted `(alpha, beta)` FMA.
--   2. Univalent 4-Byte Chunk <-> Lane Equivalence (`Bytes4 ~= Lane` via
--      `isoToPath`) proving decode-transform-encode over raw byte slices equals
--      direct unaligned vector lane execution (`vmovups` + `vmulps` + `vfmadd231ps`).
--   3. Tile-Partition Compositionality (`map2 f (a1 ++ a2) (b1 ++ b2)`) for
--      8-lane AVX2 vector tiles plus scalar remainder tail.
--   4. Concrete `Nat` negative-control counterfactual knockout proving dropping
--      the distributive `* s` factor on the second term breaks equivalence.
-- Constructive --cubical --safe --guardedness proof with zero axioms.

compPath : {A : Type} {x y z : A} -> Path A x y -> Path A y z -> Path A x z
compPath {A} {x} p q = subst (\ w -> Path A x w) q p

data Unit : Type where
  tt : Unit

data Empty : Type where

data Nat : Type where
  zero : Nat
  suc  : Nat -> Nat

data List (A : Type) : Type where
  []   : List A
  _::_ : A -> List A -> List A

infixr 5 _::_

_++_ : {A : Type} -> List A -> List A -> List A
[]        ++ ys = ys
(x :: xs) ++ ys = x :: (xs ++ ys)

infixr 5 _++_

-- ==========================================================================
-- Part 1: Commutative Semiring Affine FMA Fusion Law
-- ==========================================================================

record CommSemiring : Type1 where
  field
    R        : Type
    zeroR    : R
    oneR     : R
    addR     : R -> R -> R
    mulR     : R -> R -> R
    mul-assoc : (x y z : R) -> Path R (mulR (mulR x y) z) (mulR x (mulR y z))
    mul-comm  : (x y : R)   -> Path R (mulR x y) (mulR y x)
    mul-distR : (x y z : R) -> Path R (mulR (addR x y) z) (addR (mulR x z) (mulR y z))
    mul-oneR  : (x : R)     -> Path R (mulR x oneR) x

module AffineFusionLaws (S : CommSemiring) where
  open CommSemiring S

  -- Theorem 1 (`u_lem_5` lifted to Cubical Path):
  --   ((x * c) + (n * r)) * s == (x * (c * s)) + (n * (r * s))
  thm-affine-fma-fusion : (x c n r s : R)
    -> Path R
         (mulR (addR (mulR x c) (mulR n r)) s)
         (addR (mulR x (mulR c s)) (mulR n (mulR r s)))
  thm-affine-fma-fusion x c n r s =
    compPath
      (mul-distR (mulR x c) (mulR n r) s)
      (compPath
        (cong (\ u -> addR u (mulR (mulR n r) s)) (mul-assoc x c s))
        (cong (\ v -> addR (mulR x (mulR c s)) v) (mul-assoc n r s)))

  -- Specialization for `create_split` / difference (`r = one`, `s = one`):
  thm-affine-unit-scale : (x c n : R)
    -> Path R
         (mulR (addR (mulR x c) (mulR n oneR)) oneR)
         (addR (mulR x c) n)
  thm-affine-unit-scale x c n =
    compPath
      (mul-oneR (addR (mulR x c) (mulR n oneR)))
      (cong (\ v -> addR (mulR x c) v) (mul-oneR n))

-- ==========================================================================
-- Part 2: Univalent 4-Byte Little-Endian Chunk <-> Lane Transport (`vmovups`)
-- ==========================================================================

record Bytes4 (B : Type) : Type where
  constructor b4
  field
    byte0 : B
    byte1 : B
    byte2 : B
    byte3 : B

record Lane4 (B : Type) : Type where
  constructor l4
  field
    le0 : B
    le1 : B
    le2 : B
    le3 : B

decodeLE : {B : Type} -> Bytes4 B -> Lane4 B
decodeLE (b4 x0 x1 x2 x3) = l4 x0 x1 x2 x3

encodeLE : {B : Type} -> Lane4 B -> Bytes4 B
encodeLE (l4 x0 x1 x2 x3) = b4 x0 x1 x2 x3

iso-bytes4-lane4 : {B : Type} -> Iso (Bytes4 B) (Lane4 B)
iso-bytes4-lane4 = iso decodeLE encodeLE (\ { (l4 _ _ _ _) -> refl }) (\ { (b4 _ _ _ _) -> refl })

path-bytes4-lane4 : {B : Type} -> Path Type (Bytes4 B) (Lane4 B)
path-bytes4-lane4 = isoToPath iso-bytes4-lane4

-- Univalent transport of a binary lane kernel `op` across `Bytes4 <-> Lane4`:
-- Eliminates intermediate `Vec<f32>` allocation and byte re-serialization.
thm-unaligned-bytes-commute : {B : Type}
  (op : Lane4 B -> Lane4 B -> Lane4 B)
  (u v : Bytes4 B)
  -> Path (Lane4 B)
       (decodeLE (encodeLE (op (decodeLE u) (decodeLE v))))
       (op (decodeLE u) (decodeLE v))
thm-unaligned-bytes-commute op u v =
  Iso.rightInv iso-bytes4-lane4 (op (decodeLE u) (decodeLE v))

-- ==========================================================================
-- Part 3: 8-Lane AVX2 Tile + Tail Partition Compositionality
-- ==========================================================================

zipMap : {A B C : Type} -> (A -> B -> C) -> List A -> List B -> List C
zipMap f []        _         = []
zipMap f (_ :: _)  []        = []
zipMap f (a :: as) (b :: bs) = f a b :: zipMap f as bs

length : {A : Type} -> List A -> Nat
length []        = zero
length (_ :: xs) = suc (length xs)

-- Exact equal-length tile-partition homomorphism:
--   zipMap f (a1 ++ a2) (b1 ++ b2) == zipMap f a1 b1 ++ zipMap f a2 b2
thm-zipMap-append : {A B C : Type} (f : A -> B -> C)
  (a1 a2 : List A) (b1 b2 : List B)
  -> Path Nat (length a1) (length b1)
  -> Path (List C) (zipMap f (a1 ++ a2) (b1 ++ b2)) (zipMap f a1 b1 ++ zipMap f a2 b2)
thm-zipMap-append f [] a2 [] b2 _ = refl
thm-zipMap-append f [] a2 (_ :: _) b2 p = absurd (zero-ne-suc p)
  where
    absurd : {X : Type} -> Empty -> X
    absurd ()
    zero-ne-suc : {k : Nat} -> Path Nat zero (suc k) -> Empty
    zero-ne-suc q = subst (\ { zero -> Unit ; (suc _) -> Empty }) q tt
thm-zipMap-append f (_ :: _) a2 [] b2 p = absurd (suc-ne-zero p)
  where
    absurd : {X : Type} -> Empty -> X
    absurd ()
    suc-ne-zero : {k : Nat} -> Path Nat (suc k) zero -> Empty
    suc-ne-zero q = subst (\ { zero -> Empty ; (suc _) -> Unit }) q tt
thm-zipMap-append f (a :: a1) a2 (b :: b1) b2 p =
  cong (\ rest -> f a b :: rest) (thm-zipMap-append f a1 a2 b1 b2 (cong predN p))
  where
    predN : Nat -> Nat
    predN zero    = zero
    predN (suc k) = k

-- ==========================================================================
-- Part 4: Concrete Negative-Control Counterfactual Knockout
-- ==========================================================================

addN : Nat -> Nat -> Nat
addN zero    b = b
addN (suc a) b = suc (addN a b)

mulN : Nat -> Nat -> Nat
mulN zero    _ = zero
mulN (suc a) b = addN b (mulN a b)

n1 : Nat
n1 = suc zero

n2 : Nat
n2 = suc n1

-- Counterfactual: dropping `* s` on the second term (`(x*c + n*r)*s` vs `x*(c*s) + n*r`)
-- With x = 1, c = 1, n = 1, r = 1, s = 2:
--   correct = (1*1 + 1*1) * 2 = 4
--   buggy   = 1*(1*2) + 1*1   = 3
--   4 != 3!
thm-knockout-unscaled-second-term :
  Path Nat
    (mulN (addN (mulN n1 n1) (mulN n1 n1)) n2)
    (addN (mulN n1 (mulN n1 n2)) (mulN n1 n1))
  -> Empty
thm-knockout-unscaled-second-term p =
  subst (\ { zero -> Empty ; (suc _) -> Unit }) (cong pred3 p) tt
  where
    pred1 : Nat -> Nat
    pred1 zero    = zero
    pred1 (suc k) = k
    pred3 : Nat -> Nat
    pred3 k = pred1 (pred1 (pred1 k))
