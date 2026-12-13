{-# OPTIONS --cubical --safe --guardedness #-}
module ZeroLoopTileUnivalence where

open import Cubical.Foundations.Prelude
open import Cubical.Foundations.Isomorphism
open import Cubical.Foundations.Univalence

compPath : {A : Type} {x y z : A} -> Path A x y -> Path A y z -> Path A x z
compPath {A} {x} p q = subst (\ w -> Path A x w) q p

-- Pure 7-bit ASCII Cubical Agda proof of:
--   1. Univalent 2D Query x Corpus Loop-Interchange equivalence (isoToPath)
--   2. Univalent 4-Way Register-Blocked Tiling equivalence (Fin (4*k) == Fin k x Fin 4)
--   3. Exact Additive Sum Interchange (sum_q sum_d f(q,d) == sum_d sum_q f(q,d))
--   4. Exact Euclid-via-Norm-Identity (2*dot(a,b) + euclidSq(a,b) == normSq(a) + normSq(b))
-- Zero postulates, zero trustMe, --cubical --safe verified.

data Nat : Type where
  zero : Nat
  suc : Nat -> Nat

add : Nat -> Nat -> Nat
add zero n = n
add (suc m) n = suc (add m n)

mul : Nat -> Nat -> Nat
mul zero _ = zero
mul (suc m) n = add n (mul m n)

double : Nat -> Nat
double n = add n n

mul4 : Nat -> Nat
mul4 n = double (double n)

add-zero-r : (n : Nat) -> Path Nat (add n zero) n
add-zero-r zero = refl
add-zero-r (suc n) = cong suc (add-zero-r n)

add-suc-r : (m n : Nat) -> Path Nat (add m (suc n)) (suc (add m n))
add-suc-r zero n = refl
add-suc-r (suc m) n = cong suc (add-suc-r m n)

add-comm : (m n : Nat) -> Path Nat (add m n) (add n m)
add-comm zero n = sym (add-zero-r n)
add-comm (suc m) n = compPath (cong suc (add-comm m n)) (sym (add-suc-r n m))

add-assoc : (a b c : Nat) -> Path Nat (add (add a b) c) (add a (add b c))
add-assoc zero b c = refl
add-assoc (suc a) b c = cong suc (add-assoc a b c)

add-swap-mid : (a b c d : Nat) ->
  Path Nat (add (add a b) (add c d)) (add (add a c) (add b d))
add-swap-mid a b c d =
  compPath (add-assoc a b (add c d))
    (compPath (cong (add a) (compPath (sym (add-assoc b c d))
      (compPath (cong (\ x -> add x d) (add-comm b c)) (add-assoc c b d))))
      (sym (add-assoc a c (add b d))))

mul-zero-r : (n : Nat) -> Path Nat (mul n zero) zero
mul-zero-r zero = refl
mul-zero-r (suc n) = mul-zero-r n

mul-suc-r : (m n : Nat) -> Path Nat (mul m (suc n)) (add m (mul m n))
mul-suc-r zero n = refl
mul-suc-r (suc m) n =
  cong suc (compPath (cong (add n) (mul-suc-r m n))
    (compPath (sym (add-assoc n m (mul m n)))
      (compPath (cong (\ x -> add x (mul m n)) (add-comm n m))
        (add-assoc m n (mul m n)))))

mul-comm : (m n : Nat) -> Path Nat (mul m n) (mul n m)
mul-comm zero n = sym (mul-zero-r n)
mul-comm (suc m) n = compPath (cong (add n) (mul-comm m n)) (sym (mul-suc-r n m))

mul-distrib-l : (a b c : Nat) -> Path Nat (mul a (add b c)) (add (mul a b) (mul a c))
mul-distrib-l zero b c = refl
mul-distrib-l (suc a) b c =
  compPath (cong (add (add b c)) (mul-distrib-l a b c))
    (add-swap-mid b c (mul a b) (mul a c))

mul-distrib-r : (a b c : Nat) -> Path Nat (mul (add a b) c) (add (mul a c) (mul b c))
mul-distrib-r zero b c = refl
mul-distrib-r (suc a) b c =
  compPath (cong (add c) (mul-distrib-r a b c)) (sym (add-assoc c (mul a c) (mul b c)))

-- Product and computational recursive Fin (computes under Cubical transport, zero warnings).
data Empty : Type where

data Maybe (A : Type) : Type where
  nothing : Maybe A
  just : A -> Maybe A

data Lane4 : Type where
  l0 : Lane4
  l1 : Lane4
  l2 : Lane4
  l3 : Lane4

record Prod (A B : Type) : Type where
  constructor pair
  field
    fstP : A
    sndP : B

Fin : Nat -> Type
Fin zero = Empty
Fin (suc n) = Maybe (Fin n)

-- 1. Univalent 2D Loop-Interchange Equivalence: (Q x D) == (D x Q).
swapIso : (A B : Type) -> Iso (Prod A B) (Prod B A)
Iso.fun (swapIso A B) (pair a b) = pair b a
Iso.inv (swapIso A B) (pair b a) = pair a b
Iso.rightInv (swapIso A B) (pair _ _) = refl
Iso.leftInv (swapIso A B) (pair _ _) = refl

loopInterchangePath : (A B : Type) -> Path Type (Prod A B) (Prod B A)
loopInterchangePath A B = isoToPath (swapIso A B)

-- Univalent transport of any score matrix predicate along loopInterchangePath.
transportScoreMatrix : {A B : Type} -> (Prod A B -> Nat) -> (Prod B A -> Nat)
transportScoreMatrix {A} {B} f = transport (cong (\ X -> X -> Nat) (loopInterchangePath A B)) f

-- 2. Univalent 4-Way Panel Tiling Equivalence: Fin (4 * k) == Prod (Fin k) Lane4.
tileN : Nat -> Nat
tileN zero = zero
tileN (suc k) = suc (suc (suc (suc (tileN k))))

split4 : (k : Nat) -> Fin (tileN k) -> Prod (Fin k) Lane4
split4 zero ()
split4 (suc k) nothing = pair nothing l0
split4 (suc k) (just nothing) = pair nothing l1
split4 (suc k) (just (just nothing)) = pair nothing l2
split4 (suc k) (just (just (just nothing))) = pair nothing l3
split4 (suc k) (just (just (just (just i)))) =
  let r = split4 k i
  in pair (just (Prod.fstP r)) (Prod.sndP r)

join4 : (k : Nat) -> Prod (Fin k) Lane4 -> Fin (tileN k)
join4 zero (pair () _)
join4 (suc k) (pair nothing l0) = nothing
join4 (suc k) (pair nothing l1) = just nothing
join4 (suc k) (pair nothing l2) = just (just nothing)
join4 (suc k) (pair nothing l3) = just (just (just nothing))
join4 (suc k) (pair (just j) lane) = just (just (just (just (join4 k (pair j lane)))))

split4-join4 : (k : Nat) -> (p : Prod (Fin k) Lane4) -> Path (Prod (Fin k) Lane4) (split4 k (join4 k p)) p
split4-join4 zero (pair () _)
split4-join4 (suc k) (pair nothing l0) = refl
split4-join4 (suc k) (pair nothing l1) = refl
split4-join4 (suc k) (pair nothing l2) = refl
split4-join4 (suc k) (pair nothing l3) = refl
split4-join4 (suc k) (pair (just j) lane) =
  cong (\ r -> pair (just (Prod.fstP r)) (Prod.sndP r)) (split4-join4 k (pair j lane))

join4-split4 : (k : Nat) -> (i : Fin (tileN k)) -> Path (Fin (tileN k)) (join4 k (split4 k i)) i
join4-split4 zero ()
join4-split4 (suc k) nothing = refl
join4-split4 (suc k) (just nothing) = refl
join4-split4 (suc k) (just (just nothing)) = refl
join4-split4 (suc k) (just (just (just nothing))) = refl
join4-split4 (suc k) (just (just (just (just i)))) =
  cong (\ z -> just (just (just (just z)))) (join4-split4 k i)

tile4Iso : (k : Nat) -> Iso (Fin (tileN k)) (Prod (Fin k) Lane4)
Iso.fun (tile4Iso k) = split4 k
Iso.inv (tile4Iso k) = join4 k
Iso.rightInv (tile4Iso k) = split4-join4 k
Iso.leftInv (tile4Iso k) = join4-split4 k

-- Cubical Univalence Path: Flat corpus Fin (4*k) == 4-way tiled (Fin k x Lane4).
tile4Path : (k : Nat) -> Path Type (Fin (tileN k)) (Prod (Fin k) Lane4)
tile4Path k = isoToPath (tile4Iso k)

-- 3. Exact 2D Sum Interchange & 4-Way Tiled Sum Equivalence.
sumFin : (n : Nat) -> (Fin n -> Nat) -> Nat
sumFin zero _ = zero
sumFin (suc n) f = add (f nothing) (sumFin n (\ i -> f (just i)))

sumFin-add : (n : Nat) -> (f g : Fin n -> Nat) ->
  Path Nat (sumFin n (\ i -> add (f i) (g i))) (add (sumFin n f) (sumFin n g))
sumFin-add zero f g = refl
sumFin-add (suc n) f g =
  compPath (cong (add (add (f nothing) (g nothing))) (sumFin-add n (\ i -> f (just i)) (\ i -> g (just i))))
    (add-swap-mid (f nothing) (g nothing) (sumFin n (\ i -> f (just i))) (sumFin n (\ i -> g (just i))))

sumFin-zero : (n : Nat) -> Path Nat (sumFin n (\ _ -> zero)) zero
sumFin-zero zero = refl
sumFin-zero (suc n) = sumFin-zero n

-- Theorem 3a: Exact loop-interchange sum invariance (for Q x D <-> D x Q).
sum2D-interchange : (m n : Nat) -> (f : Fin m -> Fin n -> Nat) ->
  Path Nat (sumFin m (\ i -> sumFin n (\ j -> f i j)))
           (sumFin n (\ j -> sumFin m (\ i -> f i j)))
sum2D-interchange zero n f = sym (sumFin-zero n)
sum2D-interchange (suc m) n f =
  compPath (cong (add (sumFin n (\ j -> f nothing j))) (sum2D-interchange m n (\ i j -> f (just i) j)))
    (sym (sumFin-add n (\ j -> f nothing j) (\ j -> sumFin m (\ i -> f (just i) j))))

-- Theorem 3b: Exact 4-way register-blocked tiled sum equivalence.
sumTile4 : (k : Nat) -> (Fin (tileN k) -> Nat) -> Nat
sumTile4 k f =
  sumFin k (\ blk ->
    add (add (f (join4 k (pair blk l0)))
             (f (join4 k (pair blk l1))))
        (add (f (join4 k (pair blk l2)))
             (f (join4 k (pair blk l3)))))

sumTile4-exact : (k : Nat) -> (f : Fin (tileN k) -> Nat) ->
  Path Nat (sumFin (tileN k) f) (sumTile4 k f)
sumTile4-exact zero f = refl
sumTile4-exact (suc k) f =
  let a0 = f nothing
      a1 = f (just nothing)
      a2 = f (just (just nothing))
      a3 = f (just (just (just nothing)))
      rest = sumFin (tileN k) (\ i -> f (just (just (just (just i)))))
      ih = sumTile4-exact k (\ i -> f (just (just (just (just i)))))
      grp : Path Nat (add a0 (add a1 (add a2 (add a3 rest))))
                     (add (add (add a0 a1) (add a2 a3)) rest)
      grp = compPath (cong (\ z -> add a0 (add a1 z)) (sym (add-assoc a2 a3 rest)))
              (compPath (cong (add a0) (sym (add-assoc a1 (add a2 a3) rest)))
                (compPath (sym (add-assoc a0 (add a1 (add a2 a3)) rest))
                  (cong (\ z -> add z rest) (sym (add-assoc a0 a1 (add a2 a3))))))
  in compPath grp (cong (add (add (add a0 a1) (add a2 a3))) ih)

-- 4. Exact Euclid-via-Norm Identity (Nat non-truncating form):
--    For all a, b : Nat (and thus every u8 lane), with absDiff a b = |a - b|:
--      2 * (a * b) + (|a - b|)^2 == a^2 + b^2
absDiff : Nat -> Nat -> Nat
absDiff zero b = b
absDiff a zero = a
absDiff (suc a) (suc b) = absDiff a b

data Order (a b : Nat) : Type where
  le : (d : Nat) -> Path Nat (add a d) b -> Path Nat (absDiff a b) d -> Order a b
  ge : (d : Nat) -> Path Nat (add b d) a -> Path Nat (absDiff a b) d -> Order a b

cmpOrder : (a b : Nat) -> Order a b
cmpOrder zero b = le b refl refl
cmpOrder (suc a) zero = ge (suc a) refl refl
cmpOrder (suc a) (suc b) with cmpOrder a b
... | le d p q = le d (cong suc p) q
... | ge d p q = ge d (cong suc p) q

sq : Nat -> Nat
sq x = mul x x

sq-add : (x d : Nat) -> Path Nat (sq (add x d)) (add (add (sq x) (double (mul x d))) (sq d))
sq-add x d =
  compPath (mul-distrib-r x d (add x d))
    (compPath (cong (\ z -> add z (mul d (add x d))) (mul-distrib-l x x d))
      (compPath (cong (add (add (sq x) (mul x d))) (mul-distrib-l d x d))
        (compPath (cong (\ z -> add (add (sq x) (mul x d)) (add z (sq d))) (mul-comm d x))
          (compPath (sym (add-assoc (add (sq x) (mul x d)) (mul x d) (sq d)))
            (cong (\ z -> add z (sq d)) (add-assoc (sq x) (mul x d) (mul x d)))))))

-- Theorem 4: Exact Bilinear Norm Identity enabling fused dot + euclid + cosine.
euclid-norm-lane : (a b : Nat) ->
  Path Nat (add (double (mul a b)) (sq (absDiff a b))) (add (sq a) (sq b))
euclid-norm-lane a b with cmpOrder a b
... | le d p q =
  let lhs0 : Path Nat (add (double (mul a b)) (sq (absDiff a b)))
                      (add (double (mul a (add a d))) (sq d))
      lhs0 = compPath (cong (\ z -> add (double (mul a z)) (sq (absDiff a b))) (sym p))
               (cong (add (double (mul a (add a d)))) (cong sq q))
      lhs1 : Path Nat (add (double (mul a (add a d))) (sq d))
                      (add (add (add (sq a) (sq a)) (double (mul a d))) (sq d))
      lhs1 = cong (\ z -> add z (sq d))
               (compPath (cong double (mul-distrib-l a a d))
                 (add-swap-mid (sq a) (mul a d) (sq a) (mul a d)))
      lhs2 : Path Nat (add (add (add (sq a) (sq a)) (double (mul a d))) (sq d))
                      (add (sq a) (add (add (sq a) (double (mul a d))) (sq d)))
      lhs2 = compPath (cong (\ z -> add z (sq d)) (add-assoc (sq a) (sq a) (double (mul a d))))
               (add-assoc (sq a) (add (sq a) (double (mul a d))) (sq d))
      lhs3 : Path Nat (add (sq a) (add (add (sq a) (double (mul a d))) (sq d)))
                      (add (sq a) (sq b))
      lhs3 = cong (add (sq a)) (compPath (sym (sq-add a d)) (cong sq p))
  in compPath lhs0 (compPath lhs1 (compPath lhs2 lhs3))
... | ge d p q =
  let lhs0 : Path Nat (add (double (mul a b)) (sq (absDiff a b)))
                      (add (double (mul b (add b d))) (sq d))
      lhs0 = compPath (cong (\ z -> add (double z) (sq (absDiff a b))) (mul-comm a b))
               (compPath (cong (\ z -> add (double (mul b z)) (sq (absDiff a b))) (sym p))
                 (cong (add (double (mul b (add b d)))) (cong sq q)))
      lhs1 : Path Nat (add (double (mul b (add b d))) (sq d))
                      (add (add (add (sq b) (sq b)) (double (mul b d))) (sq d))
      lhs1 = cong (\ z -> add z (sq d))
               (compPath (cong double (mul-distrib-l b b d))
                 (add-swap-mid (sq b) (mul b d) (sq b) (mul b d)))
      lhs2 : Path Nat (add (add (add (sq b) (sq b)) (double (mul b d))) (sq d))
                      (add (sq b) (add (add (sq b) (double (mul b d))) (sq d)))
      lhs2 = compPath (cong (\ z -> add z (sq d)) (add-assoc (sq b) (sq b) (double (mul b d))))
               (add-assoc (sq b) (add (sq b) (double (mul b d))) (sq d))
      lhs3 : Path Nat (add (sq b) (add (add (sq b) (double (mul b d))) (sq d)))
                      (add (sq a) (sq b))
      lhs3 = compPath (cong (add (sq b)) (compPath (sym (sq-add b d)) (cong sq p)))
               (add-comm (sq b) (sq a))
  in compPath lhs0 (compPath lhs1 (compPath lhs2 lhs3))
