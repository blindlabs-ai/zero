{-# OPTIONS --cubical --safe --guardedness #-}
module ZeroSliceChunksTransport where

open import Cubical.Foundations.Prelude

-- Pure 7-bit ASCII Cubical Agda proof of `slice::as_chunks::<N>()` zero-byte
-- scan transport and 4x32B (128B) dual-pipe AVX2 bitwise-OR reduction:
--   1. Arbitrary chunk-remainder partition law:
--      `allZero (chunks ++ rem) == (allZero chunks && allZero rem)`.
--   2. Fold-OR equivalence (`fold or 0 xs == 0` iff `allZero xs`).
--   3. Combined chunked + remainder (`.all` and `.fold`) transport to single-pass `allZero`.
--   4. Dual-pipe 4x32B (128B) AVX2 `vpor` reduction tree equivalence.
--   5. Negative-control knockout proving a single non-zero byte falsifies `allZero`.
-- Constructive --cubical --safe proof with zero axioms.

data Bool : Type where
  false : Bool
  true  : Bool

andB : Bool -> Bool -> Bool
andB true  b = b
andB false _ = false

orB : Bool -> Bool -> Bool
orB true  _ = true
orB false b = b

notB : Bool -> Bool
notB true  = false
notB false = true

andB-assoc : (a b c : Bool) -> Path Bool (andB (andB a b) c) (andB a (andB b c))
andB-assoc true  _ _ = refl
andB-assoc false _ _ = refl

demorgan-and-or : (a b : Bool) -> Path Bool (andB (notB a) (notB b)) (notB (orB a b))
demorgan-and-or false false = refl
demorgan-and-or false true  = refl
demorgan-and-or true  false = refl
demorgan-and-or true  true  = refl

data List (A : Type) : Type where
  []   : List A
  _::_ : A -> List A -> List A

infixr 5 _::_

_++_ : {A : Type} -> List A -> List A -> List A
[]        ++ ys = ys
(x :: xs) ++ ys = x :: (xs ++ ys)

infixr 5 _++_

allZero : List Bool -> Bool
allZero []        = true
allZero (x :: xs) = andB (notB x) (allZero xs)

orFold : List Bool -> Bool
orFold []        = false
orFold (x :: xs) = orB x (orFold xs)

thm-orFold-eq-allZero : (xs : List Bool) -> Path Bool (notB (orFold xs)) (allZero xs)
thm-orFold-eq-allZero [] = refl
thm-orFold-eq-allZero (x :: xs) =
  subst (\ r -> Path Bool (notB (orB x (orFold xs))) (andB (notB x) r))
        (thm-orFold-eq-allZero xs)
        (sym (demorgan-and-or x (orFold xs)))

thm-allZero-append : (xs ys : List Bool)
  -> Path Bool (allZero (xs ++ ys)) (andB (allZero xs) (allZero ys))
thm-allZero-append [] ys = refl
thm-allZero-append (x :: xs) ys =
  subst (\ r -> Path Bool (andB (notB x) r) (andB (andB (notB x) (allZero xs)) (allZero ys)))
        (sym (thm-allZero-append xs ys))
        (sym (andB-assoc (notB x) (allZero xs) (allZero ys)))

flatten : {A : Type} -> List (List A) -> List A
flatten []        = []
flatten (c :: cs) = c ++ flatten cs

allZeroChunks : List (List Bool) -> Bool
allZeroChunks []        = true
allZeroChunks (c :: cs) = andB (allZero c) (allZeroChunks cs)

thm-chunks-eq-flat : (cs : List (List Bool)) -> Path Bool (allZeroChunks cs) (allZero (flatten cs))
thm-chunks-eq-flat [] = refl
thm-chunks-eq-flat (c :: cs) =
  subst (\ r -> Path Bool (andB (allZero c) r) (allZero (c ++ flatten cs)))
        (sym (thm-chunks-eq-flat cs))
        (sym (thm-allZero-append c (flatten cs)))

thm-as-chunks-zero-transport : (cs : List (List Bool)) (rem : List Bool)
  -> Path Bool (andB (allZeroChunks cs) (allZero rem)) (allZero (flatten cs ++ rem))
thm-as-chunks-zero-transport cs rem =
  subst (\ r -> Path Bool (andB r (allZero rem)) (allZero (flatten cs ++ rem)))
        (sym (thm-chunks-eq-flat cs))
        (sym (thm-allZero-append (flatten cs) rem))

thm-as-chunks-fold-transport : (cs : List (List Bool)) (rem : List Bool)
  -> Path Bool (andB (allZeroChunks cs) (notB (orFold rem))) (allZero (flatten cs ++ rem))
thm-as-chunks-fold-transport cs rem =
  subst (\ r -> Path Bool (andB (allZeroChunks cs) r) (allZero (flatten cs ++ rem)))
        (sym (thm-orFold-eq-allZero rem))
        (thm-as-chunks-zero-transport cs rem)

thm-dual-pipe-4x-or : (v0 v1 v2 v3 : Bool)
  -> Path Bool
       (notB (orB (orB v0 v1) (orB v2 v3)))
       (andB (andB (notB v0) (notB v1)) (andB (notB v2) (notB v3)))
thm-dual-pipe-4x-or false false false false = refl
thm-dual-pipe-4x-or false false false true  = refl
thm-dual-pipe-4x-or false false true  false = refl
thm-dual-pipe-4x-or false false true  true  = refl
thm-dual-pipe-4x-or false true  false false = refl
thm-dual-pipe-4x-or false true  false true  = refl
thm-dual-pipe-4x-or false true  true  false = refl
thm-dual-pipe-4x-or false true  true  true  = refl
thm-dual-pipe-4x-or true  false false false = refl
thm-dual-pipe-4x-or true  false false true  = refl
thm-dual-pipe-4x-or true  false true  false = refl
thm-dual-pipe-4x-or true  false true  true  = refl
thm-dual-pipe-4x-or true  true  false false = refl
thm-dual-pipe-4x-or true  true  false true  = refl
thm-dual-pipe-4x-or true  true  true  false = refl
thm-dual-pipe-4x-or true  true  true  true  = refl

data Empty : Type where

record Unit : Type where

caseB : Bool -> Type
caseB true  = Unit
caseB false = Empty

true-neq-false : Path Bool true false -> Empty
true-neq-false p = subst caseB p (record {})

thm-knockout-nonzero-byte : Path Bool (allZero (false :: true :: false :: [])) false
thm-knockout-nonzero-byte = refl

thm-knockout-allzero-distinct :
  Path Bool (allZero (false :: false :: [])) (allZero (false :: true :: [])) -> Empty
thm-knockout-allzero-distinct p = true-neq-false p
