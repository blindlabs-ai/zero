{-# OPTIONS --cubical --safe --guardedness #-}
module ZeroHarleySealCSA where

open import Cubical.Foundations.Prelude
open import Cubical.Foundations.HLevels

compPath : {A : Type} {x y z : A} -> Path A x y -> Path A y z -> Path A x z
compPath {A} {x} p q = subst (\ w -> Path A x w) q p

data Unit : Type where
  tt : Unit

data Empty : Type where

-- Pure 7-bit ASCII Cubical Agda specification for Harley-Seal 3:2 Carry-Save
-- Adder (CSA) bit-compression trees over AVX2 256-bit YMM lanes.
-- Zero postulates, zero trustMe, --cubical --safe verified.

data Bit : Type where
  O : Bit
  I1 : Bit

data Nat : Type where
  zero : Nat
  suc : Nat -> Nat

add : Nat -> Nat -> Nat
add zero n = n
add (suc m) n = suc (add m n)

double : Nat -> Nat
double n = add n n

mul4 : Nat -> Nat
mul4 n = double (double n)

mul8 : Nat -> Nat
mul8 n = double (mul4 n)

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

double-add : (a b : Nat) -> Path Nat (double (add a b)) (add (double a) (double b))
double-add a b = add-swap-mid a b a b

mul4-add : (a b : Nat) -> Path Nat (mul4 (add a b)) (add (mul4 a) (mul4 b))
mul4-add a b = compPath (cong double (double-add a b)) (double-add (double a) (double b))

-- Bitwise operations matching AVX2 vpxor, vpand, vpor on each bit lane.
xorB : Bit -> Bit -> Bit
xorB O b = b
xorB I1 O = I1
xorB I1 I1 = O

andB : Bit -> Bit -> Bit
andB O _ = O
andB I1 b = b

orB : Bit -> Bit -> Bit
orB O b = b
orB I1 _ = I1

popBit : Bit -> Nat
popBit O = zero
popBit I1 = suc zero

-- 5-instruction AVX2 3:2 Carry-Save Adder:
--   u = a ^ b; c = (a & b) | (u & x); s = u ^ x
csaSum : Bit -> Bit -> Bit -> Bit
csaSum a b c = xorB (xorB a b) c

csaCarry : Bit -> Bit -> Bit -> Bit
csaCarry a b c = orB (andB a b) (andB (xorB a b) c)

-- Theorem 1: Exact bit-count conservation of one 3:2 CSA step.
csa32-exact : (a b c : Bit) ->
  Path Nat
    (add (popBit a) (add (popBit b) (popBit c)))
    (add (popBit (csaSum a b c)) (double (popBit (csaCarry a b c))))
csa32-exact O O O = refl
csa32-exact O O I1 = refl
csa32-exact O I1 O = refl
csa32-exact O I1 I1 = refl
csa32-exact I1 O O = refl
csa32-exact I1 O I1 = refl
csa32-exact I1 I1 O = refl
csa32-exact I1 I1 I1 = refl

-- Permutation symmetries of CSA (used to descend out of the Bag3 HIT).
csaSum-swap12 : (a b c : Bit) -> Path Bit (csaSum a b c) (csaSum b a c)
csaSum-swap12 O O _ = refl
csaSum-swap12 O I1 _ = refl
csaSum-swap12 I1 O _ = refl
csaSum-swap12 I1 I1 _ = refl

csaSum-swap23 : (a b c : Bit) -> Path Bit (csaSum a b c) (csaSum a c b)
csaSum-swap23 O O O = refl
csaSum-swap23 O O I1 = refl
csaSum-swap23 O I1 O = refl
csaSum-swap23 O I1 I1 = refl
csaSum-swap23 I1 O O = refl
csaSum-swap23 I1 O I1 = refl
csaSum-swap23 I1 I1 O = refl
csaSum-swap23 I1 I1 I1 = refl

csaCarry-swap12 : (a b c : Bit) -> Path Bit (csaCarry a b c) (csaCarry b a c)
csaCarry-swap12 O O _ = refl
csaCarry-swap12 O I1 _ = refl
csaCarry-swap12 I1 O _ = refl
csaCarry-swap12 I1 I1 _ = refl

csaCarry-swap23 : (a b c : Bit) -> Path Bit (csaCarry a b c) (csaCarry a c b)
csaCarry-swap23 O O O = refl
csaCarry-swap23 O O I1 = refl
csaCarry-swap23 O I1 O = refl
csaCarry-swap23 O I1 I1 = refl
csaCarry-swap23 I1 O O = refl
csaCarry-swap23 I1 O I1 = refl
csaCarry-swap23 I1 I1 O = refl
csaCarry-swap23 I1 I1 I1 = refl

-- Bit is a discrete set (for HIT set-truncation eliminations).
Bit-encode : Bit -> Bit -> Type
Bit-encode O O = Unit
Bit-encode I1 I1 = Unit
Bit-encode O I1 = Empty
Bit-encode I1 O = Empty

Bit-refl : (b : Bit) -> Bit-encode b b
Bit-refl O = tt
Bit-refl I1 = tt

Bit-decode : (a b : Bit) -> Bit-encode a b -> Path Bit a b
Bit-decode O O _ = refl
Bit-decode I1 I1 _ = refl

isPropBitEncode : (a b : Bit) -> isProp (Bit-encode a b)
isPropBitEncode O O tt tt = refl
isPropBitEncode I1 I1 tt tt = refl
isPropBitEncode O I1 ()
isPropBitEncode I1 O ()

Bit-enc : (x y : Bit) -> Path Bit x y -> Bit-encode x y
Bit-enc x y r = subst (Bit-encode x) r (Bit-refl x)

Bit-sec-refl : (x : Bit) -> Path (Path Bit x x) (Bit-decode x x (Bit-enc x x refl)) refl
Bit-sec-refl O = cong (Bit-decode O O) (isPropBitEncode O O (Bit-enc O O refl) tt)
Bit-sec-refl I1 = cong (Bit-decode I1 I1) (isPropBitEncode I1 I1 (Bit-enc I1 I1 refl) tt)

Bit-sec : (x y : Bit) -> (r : Path Bit x y) -> Path (Path Bit x y) (Bit-decode x y (Bit-enc x y r)) r
Bit-sec x y r = J (\ y' r' -> Path (Path Bit x y') (Bit-decode x y' (Bit-enc x y' r')) r') (Bit-sec-refl x) r

isSetBit : isSet Bit
isSetBit a b p q =
  compPath (sym (Bit-sec a b p))
    (compPath (cong (Bit-decode a b) (isPropBitEncode a b (Bit-enc a b p) (Bit-enc a b q))) (Bit-sec a b q))

-- Higher Inductive Type (HIT): S_3 unordered bag of 3 bit lanes.
-- Any permutation of 3 SIMD XOR-loads maps to the same quotient point.
data Bag3 : Type where
  bag : Bit -> Bit -> Bit -> Bag3
  swap12 : (a b c : Bit) -> Path Bag3 (bag a b c) (bag b a c)
  swap23 : (a b c : Bit) -> Path Bag3 (bag a b c) (bag a c b)
  trunc : isSet Bag3

-- Theorem 2: CSA sum and carry descend constructively out of the Bag3 HIT.
csaSumBag : Bag3 -> Bit
csaSumBag (bag a b c) = csaSum a b c
csaSumBag (swap12 a b c i) = csaSum-swap12 a b c i
csaSumBag (swap23 a b c i) = csaSum-swap23 a b c i
csaSumBag (trunc x y p q i j) =
  isSetBit (csaSumBag x) (csaSumBag y) (cong csaSumBag p) (cong csaSumBag q) i j

csaCarryBag : Bag3 -> Bit
csaCarryBag (bag a b c) = csaCarry a b c
csaCarryBag (swap12 a b c i) = csaCarry-swap12 a b c i
csaCarryBag (swap23 a b c i) = csaCarry-swap23 a b c i
csaCarryBag (trunc x y p q i j) =
  isSetBit (csaCarryBag x) (csaCarryBag y) (cong csaCarryBag p) (cong csaCarryBag q) i j

-- Full 8-vector Harley-Seal CSA compressor (compresses 8 AVX2 32B XOR loads = 256B
-- into 1 nibble_lut call on eights, an 8x reduction in vpshufb instructions).
record Csa8Out : Type where
  constructor mkCsa8
  field
    o1 : Bit
    o2 : Bit
    o4 : Bit
    o8 : Bit

csa8Step : Bit -> Bit -> Bit ->
           Bit -> Bit -> Bit -> Bit -> Bit -> Bit -> Bit -> Bit -> Csa8Out
csa8Step ones twos fours x0 x1 x2 x3 x4 x5 x6 x7 =
  let onesA = csaSum ones x0 x1
      twosA = csaCarry ones x0 x1
      onesB = csaSum onesA x2 x3
      twosB = csaCarry onesA x2 x3
      twos1 = csaSum twos twosA twosB
      foursA = csaCarry twos twosA twosB
      onesC = csaSum onesB x4 x5
      twosC = csaCarry onesB x4 x5
      onesD = csaSum onesC x6 x7
      twosD = csaCarry onesC x6 x7
      twos2 = csaSum twos1 twosC twosD
      foursB = csaCarry twos1 twosC twosD
      fours1 = csaSum fours foursA foursB
      eights = csaCarry fours foursA foursB
  in mkCsa8 onesD twos2 fours1 eights

csa8WeightedIn : Bit -> Bit -> Bit ->
                 Bit -> Bit -> Bit -> Bit -> Bit -> Bit -> Bit -> Bit -> Nat
csa8WeightedIn ones twos fours x0 x1 x2 x3 x4 x5 x6 x7 =
  add (add (popBit ones) (add (double (popBit twos)) (mul4 (popBit fours))))
      (add (add (add (popBit x0) (popBit x1)) (add (popBit x2) (popBit x3)))
           (add (add (popBit x4) (popBit x5)) (add (popBit x6) (popBit x7))))

csa8WeightedOut : Csa8Out -> Nat
csa8WeightedOut (mkCsa8 o1 o2 o4 o8) =
  add (popBit o1) (add (double (popBit o2)) (add (mul4 (popBit o4)) (mul8 (popBit o8))))

-- Helper: 4-input CSA stage conservation (2 level-0 CSAs + 1 level-1 CSA).
record Csa4Out : Type where
  constructor mkCsa4
  field
    c1 : Bit
    c2 : Bit
    c4 : Bit

csa4Step : Bit -> Bit -> Bit -> Bit -> Bit -> Bit -> Csa4Out
csa4Step ones twos x0 x1 x2 x3 =
  let onesA = csaSum ones x0 x1
      twosA = csaCarry ones x0 x1
      onesB = csaSum onesA x2 x3
      twosB = csaCarry onesA x2 x3
      twos1 = csaSum twos twosA twosB
      foursA = csaCarry twos twosA twosB
  in mkCsa4 onesB twos1 foursA

csa4WeightedIn : Bit -> Bit -> Bit -> Bit -> Bit -> Bit -> Nat
csa4WeightedIn ones twos x0 x1 x2 x3 =
  add (add (popBit ones) (double (popBit twos)))
      (add (add (popBit x0) (popBit x1)) (add (popBit x2) (popBit x3)))

csa4WeightedOut : Csa4Out -> Nat
csa4WeightedOut (mkCsa4 c1 c2 c4) =
  add (popBit c1) (add (double (popBit c2)) (mul4 (popBit c4)))

-- Exhaustive constructive proof for 4-input stage (64 cases = instant normalization).
csa4-exact : (ones twos x0 x1 x2 x3 : Bit) ->
  Path Nat (csa4WeightedIn ones twos x0 x1 x2 x3)
           (csa4WeightedOut (csa4Step ones twos x0 x1 x2 x3))
csa4-exact ones twos x0 x1 x2 x3 =
  let onesA = csaSum ones x0 x1
      twosA = csaCarry ones x0 x1
      onesB = csaSum onesA x2 x3
      twosB = csaCarry onesA x2 x3
      twos1 = csaSum twos twosA twosB
      foursA = csaCarry twos twosA twosB
      p1 : Path Nat (add (popBit ones) (add (popBit x0) (popBit x1)))
                    (add (popBit onesA) (double (popBit twosA)))
      p1 = csa32-exact ones x0 x1
      p2 : Path Nat (add (popBit onesA) (add (popBit x2) (popBit x3)))
                    (add (popBit onesB) (double (popBit twosB)))
      p2 = csa32-exact onesA x2 x3
      p3 : Path Nat (add (popBit twos) (add (popBit twosA) (popBit twosB)))
                    (add (popBit twos1) (double (popBit foursA)))
      p3 = csa32-exact twos twosA twosB
      s1 = add-swap-mid (popBit ones) (double (popBit twos)) (add (popBit x0) (popBit x1)) (add (popBit x2) (popBit x3))
      s2 = cong (\ z -> add z (add (double (popBit twos)) (add (popBit x2) (popBit x3)))) p1
      s3 = add-swap-mid (popBit onesA) (double (popBit twosA)) (double (popBit twos)) (add (popBit x2) (popBit x3))
      s4 = compPath (cong (add (add (popBit onesA) (double (popBit twos)))) (add-comm (double (popBit twosA)) (add (popBit x2) (popBit x3))))
             (add-swap-mid (popBit onesA) (double (popBit twos)) (add (popBit x2) (popBit x3)) (double (popBit twosA)))
      s5 = cong (\ z -> add z (add (double (popBit twos)) (double (popBit twosA)))) p2
      s6 = compPath (add-assoc (popBit onesB) (double (popBit twosB)) (add (double (popBit twos)) (double (popBit twosA))))
             (cong (add (popBit onesB))
               (compPath (add-comm (double (popBit twosB)) (add (double (popBit twos)) (double (popBit twosA))))
                 (compPath (add-assoc (double (popBit twos)) (double (popBit twosA)) (double (popBit twosB)))
                   (compPath (cong (add (double (popBit twos))) (sym (double-add (popBit twosA) (popBit twosB))))
                     (compPath (sym (double-add (popBit twos) (add (popBit twosA) (popBit twosB))))
                       (compPath (cong double p3) (double-add (popBit twos1) (double (popBit foursA)))))))))
  in compPath s1 (compPath s2 (compPath s3 (compPath s4 (compPath s5 s6))))

-- Theorem 3: Exact 8-vector Harley-Seal CSA conservation (composing two csa4 stages + top CSA).
csa8-exact : (ones twos fours x0 x1 x2 x3 x4 x5 x6 x7 : Bit) ->
  Path Nat
    (csa8WeightedIn ones twos fours x0 x1 x2 x3 x4 x5 x6 x7)
    (csa8WeightedOut (csa8Step ones twos fours x0 x1 x2 x3 x4 x5 x6 x7))
csa8-exact ones twos fours x0 x1 x2 x3 x4 x5 x6 x7 =
  let stA = csa4Step ones twos x0 x1 x2 x3
      onesB = Csa4Out.c1 stA
      twos1 = Csa4Out.c2 stA
      foursA = Csa4Out.c4 stA
      stB = csa4Step onesB twos1 x4 x5 x6 x7
      onesD = Csa4Out.c1 stB
      twos2 = Csa4Out.c2 stB
      foursB = Csa4Out.c4 stB
      fours1 = csaSum fours foursA foursB
      eights = csaCarry fours foursA foursB
      qA = csa4-exact ones twos x0 x1 x2 x3
      qB = csa4-exact onesB twos1 x4 x5 x6 x7
      qTop = csa32-exact fours foursA foursB
      a01 = add (add (popBit x0) (popBit x1)) (add (popBit x2) (popBit x3))
      a47 = add (add (popBit x4) (popBit x5)) (add (popBit x6) (popBit x7))
      ot = add (popBit ones) (double (popBit twos))
      f4 = mul4 (popBit fours)
      step1 : Path Nat (csa8WeightedIn ones twos fours x0 x1 x2 x3 x4 x5 x6 x7)
                       (add (add ot a01) (add f4 a47))
      step1 = compPath (cong (\ z -> add z (add a01 a47)) (sym (add-assoc (popBit ones) (double (popBit twos)) f4)))
                (add-swap-mid ot f4 a01 a47)
      step2 : Path Nat (add (add ot a01) (add f4 a47))
                       (add (add (add (popBit onesB) (double (popBit twos1))) (mul4 (popBit foursA))) (add f4 a47))
      step2 = cong (\ z -> add z (add f4 a47))
                (compPath qA (sym (add-assoc (popBit onesB) (double (popBit twos1)) (mul4 (popBit foursA)))))
      step3 : Path Nat (add (add (add (popBit onesB) (double (popBit twos1))) (mul4 (popBit foursA))) (add f4 a47))
                       (add (add (add (popBit onesB) (double (popBit twos1))) a47) (add f4 (mul4 (popBit foursA))))
      step3 = compPath (cong (add (add (add (popBit onesB) (double (popBit twos1))) (mul4 (popBit foursA)))) (add-comm f4 a47))
                (compPath (add-swap-mid (add (popBit onesB) (double (popBit twos1))) (mul4 (popBit foursA)) a47 f4)
                  (cong (add (add (add (popBit onesB) (double (popBit twos1))) a47)) (add-comm (mul4 (popBit foursA)) f4)))
      step4 : Path Nat (add (add (add (popBit onesB) (double (popBit twos1))) a47) (add f4 (mul4 (popBit foursA))))
                       (add (add (popBit onesD) (add (double (popBit twos2)) (mul4 (popBit foursB)))) (add f4 (mul4 (popBit foursA))))
      step4 = cong (\ z -> add z (add f4 (mul4 (popBit foursA)))) qB
      step5 : Path Nat (add (add (popBit onesD) (add (double (popBit twos2)) (mul4 (popBit foursB)))) (add f4 (mul4 (popBit foursA))))
                       (add (popBit onesD) (add (double (popBit twos2)) (add f4 (add (mul4 (popBit foursA)) (mul4 (popBit foursB))))))
      step5 = compPath (add-assoc (popBit onesD) (add (double (popBit twos2)) (mul4 (popBit foursB))) (add f4 (mul4 (popBit foursA))))
                (cong (add (popBit onesD))
                  (compPath (add-assoc (double (popBit twos2)) (mul4 (popBit foursB)) (add f4 (mul4 (popBit foursA))))
                    (cong (add (double (popBit twos2)))
                      (compPath (add-comm (mul4 (popBit foursB)) (add f4 (mul4 (popBit foursA))))
                        (add-assoc f4 (mul4 (popBit foursA)) (mul4 (popBit foursB)))))))
      step6 : Path Nat (add f4 (add (mul4 (popBit foursA)) (mul4 (popBit foursB))))
                       (add (mul4 (popBit fours1)) (mul8 (popBit eights)))
      step6 = compPath (cong (add f4) (sym (mul4-add (popBit foursA) (popBit foursB))))
                (compPath (sym (mul4-add (popBit fours) (add (popBit foursA) (popBit foursB))))
                  (compPath (cong mul4 qTop) (mul4-add (popBit fours1) (double (popBit eights)))))
  in compPath step1 (compPath step2 (compPath step3 (compPath step4 (compPath step5
       (cong (\ z -> add (popBit onesD) (add (double (popBit twos2)) z)) step6)))))

-- Recursive cubical vector type (computes cleanly under transport, zero indexed-match warnings).
record Pair (A B : Type) : Type where
  constructor mkPair
  field
    fstP : A
    sndP : B

Vec : Type -> Nat -> Type
Vec A zero = Unit
Vec A (suc n) = Pair A (Vec A n)

popVec : (n : Nat) -> Vec Bit n -> Nat
popVec zero _ = zero
popVec (suc n) (mkPair b bs) = add (popBit b) (popVec n bs)

record Csa8VecOut (n : Nat) : Type where
  constructor mkCsa8Vec
  field
    vo1 : Vec Bit n
    vo2 : Vec Bit n
    vo4 : Vec Bit n
    vo8 : Vec Bit n

csa8VecStep : (n : Nat) ->
  Vec Bit n -> Vec Bit n -> Vec Bit n ->
  Vec Bit n -> Vec Bit n -> Vec Bit n -> Vec Bit n ->
  Vec Bit n -> Vec Bit n -> Vec Bit n -> Vec Bit n ->
  Csa8VecOut n
csa8VecStep zero _ _ _ _ _ _ _ _ _ _ _ = mkCsa8Vec tt tt tt tt
csa8VecStep (suc n) (mkPair o os) (mkPair t ts) (mkPair f fs)
            (mkPair x0 xs0) (mkPair x1 xs1) (mkPair x2 xs2) (mkPair x3 xs3)
            (mkPair x4 xs4) (mkPair x5 xs5) (mkPair x6 xs6) (mkPair x7 xs7) =
  let h = csa8Step o t f x0 x1 x2 x3 x4 x5 x6 x7
      tl = csa8VecStep n os ts fs xs0 xs1 xs2 xs3 xs4 xs5 xs6 xs7
  in mkCsa8Vec (mkPair (Csa8Out.o1 h) (Csa8VecOut.vo1 tl))
               (mkPair (Csa8Out.o2 h) (Csa8VecOut.vo2 tl))
               (mkPair (Csa8Out.o4 h) (Csa8VecOut.vo4 tl))
               (mkPair (Csa8Out.o8 h) (Csa8VecOut.vo8 tl))

csa8VecWeightedIn : (n : Nat) ->
  Vec Bit n -> Vec Bit n -> Vec Bit n ->
  Vec Bit n -> Vec Bit n -> Vec Bit n -> Vec Bit n ->
  Vec Bit n -> Vec Bit n -> Vec Bit n -> Vec Bit n -> Nat
csa8VecWeightedIn n o t f x0 x1 x2 x3 x4 x5 x6 x7 =
  add (add (popVec n o) (add (double (popVec n t)) (mul4 (popVec n f))))
      (add (add (add (popVec n x0) (popVec n x1)) (add (popVec n x2) (popVec n x3)))
           (add (add (popVec n x4) (popVec n x5)) (add (popVec n x6) (popVec n x7))))

csa8VecWeightedOut : (n : Nat) -> Csa8VecOut n -> Nat
csa8VecWeightedOut n (mkCsa8Vec vo1 vo2 vo4 vo8) =
  add (popVec n vo1) (add (double (popVec n vo2)) (add (mul4 (popVec n vo4)) (mul8 (popVec n vo8))))

-- Theorem 4: Exact n-bit (n = 256 AVX2 YMM) Harley-Seal 8-vector CSA conservation!
mul8-add : (a b : Nat) -> Path Nat (mul8 (add a b)) (add (mul8 a) (mul8 b))
mul8-add a b = compPath (cong double (mul4-add a b)) (double-add (mul4 a) (mul4 b))

csa8Vec-exact : (n : Nat) ->
  (o t f x0 x1 x2 x3 x4 x5 x6 x7 : Vec Bit n) ->
  Path Nat (csa8VecWeightedIn n o t f x0 x1 x2 x3 x4 x5 x6 x7)
           (csa8VecWeightedOut n (csa8VecStep n o t f x0 x1 x2 x3 x4 x5 x6 x7))
csa8Vec-exact zero _ _ _ _ _ _ _ _ _ _ _ = refl
csa8Vec-exact (suc n) (mkPair o os) (mkPair t ts) (mkPair f fs)
              (mkPair x0 xs0) (mkPair x1 xs1) (mkPair x2 xs2) (mkPair x3 xs3)
              (mkPair x4 xs4) (mkPair x5 xs5) (mkPair x6 xs6) (mkPair x7 xs7) =
  let h = csa8Step o t f x0 x1 x2 x3 x4 x5 x6 x7
      tl = csa8VecStep n os ts fs xs0 xs1 xs2 xs3 xs4 xs5 xs6 xs7
      pHead = csa8-exact o t f x0 x1 x2 x3 x4 x5 x6 x7
      pTail = csa8Vec-exact n os ts fs xs0 xs1 xs2 xs3 xs4 xs5 xs6 xs7
      -- Split LHS into Head + Tail
      lhsL : Path Nat
        (add (add (popBit o) (popVec n os))
             (add (double (add (popBit t) (popVec n ts))) (mul4 (add (popBit f) (popVec n fs)))))
        (add (add (popBit o) (add (double (popBit t)) (mul4 (popBit f))))
             (add (popVec n os) (add (double (popVec n ts)) (mul4 (popVec n fs)))))
      lhsL = compPath
        (cong (add (add (popBit o) (popVec n os)))
          (compPath (cong (\ z -> add z (mul4 (add (popBit f) (popVec n fs)))) (double-add (popBit t) (popVec n ts)))
            (compPath (cong (add (add (double (popBit t)) (double (popVec n ts)))) (mul4-add (popBit f) (popVec n fs)))
              (add-swap-mid (double (popBit t)) (double (popVec n ts)) (mul4 (popBit f)) (mul4 (popVec n fs))))))
        (add-swap-mid (popBit o) (popVec n os) (add (double (popBit t)) (mul4 (popBit f))) (add (double (popVec n ts)) (mul4 (popVec n fs))))
      lhsR01 = add-swap-mid (popBit x0) (popVec n xs0) (popBit x1) (popVec n xs1)
      lhsR23 = add-swap-mid (popBit x2) (popVec n xs2) (popBit x3) (popVec n xs3)
      lhsR45 = add-swap-mid (popBit x4) (popVec n xs4) (popBit x5) (popVec n xs5)
      lhsR67 = add-swap-mid (popBit x6) (popVec n xs6) (popBit x7) (popVec n xs7)
      lhsR03 = compPath (cong (\ z -> add z (add (add (popBit x2) (popVec n xs2)) (add (popBit x3) (popVec n xs3)))) lhsR01)
                 (compPath (cong (add (add (add (popBit x0) (popBit x1)) (add (popVec n xs0) (popVec n xs1)))) lhsR23)
                   (add-swap-mid (add (popBit x0) (popBit x1)) (add (popVec n xs0) (popVec n xs1))
                                 (add (popBit x2) (popBit x3)) (add (popVec n xs2) (popVec n xs3))))
      lhsR47 = compPath (cong (\ z -> add z (add (add (popBit x6) (popVec n xs6)) (add (popBit x7) (popVec n xs7)))) lhsR45)
                 (compPath (cong (add (add (add (popBit x4) (popBit x5)) (add (popVec n xs4) (popVec n xs5)))) lhsR67)
                   (add-swap-mid (add (popBit x4) (popBit x5)) (add (popVec n xs4) (popVec n xs5))
                                 (add (popBit x6) (popBit x7)) (add (popVec n xs6) (popVec n xs7))))
      lhsR = compPath (cong (\ z -> add z (add (add (add (popBit x4) (popVec n xs4)) (add (popBit x5) (popVec n xs5)))
                                               (add (add (popBit x6) (popVec n xs6)) (add (popBit x7) (popVec n xs7))))) lhsR03)
               (compPath (cong (add (add (add (add (popBit x0) (popBit x1)) (add (popBit x2) (popBit x3)))
                                         (add (add (popVec n xs0) (popVec n xs1)) (add (popVec n xs2) (popVec n xs3))))) lhsR47)
                 (add-swap-mid (add (add (popBit x0) (popBit x1)) (add (popBit x2) (popBit x3)))
                               (add (add (popVec n xs0) (popVec n xs1)) (add (popVec n xs2) (popVec n xs3)))
                               (add (add (popBit x4) (popBit x5)) (add (popBit x6) (popBit x7)))
                               (add (add (popVec n xs4) (popVec n xs5)) (add (popVec n xs6) (popVec n xs7)))))
      lhsTrue = compPath
        (cong (\ z -> add z (add (add (add (add (popBit x0) (popVec n xs0)) (add (popBit x1) (popVec n xs1)))
                                      (add (add (popBit x2) (popVec n xs2)) (add (popBit x3) (popVec n xs3))))
                                 (add (add (add (popBit x4) (popVec n xs4)) (add (popBit x5) (popVec n xs5)))
                                      (add (add (popBit x6) (popVec n xs6)) (add (popBit x7) (popVec n xs7)))))) lhsL)
        (compPath (cong (add (add (add (popBit o) (add (double (popBit t)) (mul4 (popBit f))))
                                  (add (popVec n os) (add (double (popVec n ts)) (mul4 (popVec n fs)))))) lhsR)
          (add-swap-mid (add (popBit o) (add (double (popBit t)) (mul4 (popBit f))))
                        (add (popVec n os) (add (double (popVec n ts)) (mul4 (popVec n fs))))
                        (add (add (add (popBit x0) (popBit x1)) (add (popBit x2) (popBit x3)))
                             (add (add (popBit x4) (popBit x5)) (add (popBit x6) (popBit x7))))
                        (add (add (add (popVec n xs0) (popVec n xs1)) (add (popVec n xs2) (popVec n xs3)))
                             (add (add (popVec n xs4) (popVec n xs5)) (add (popVec n xs6) (popVec n xs7))))))
      rhs48 : Path Nat
        (add (mul4 (add (popBit (Csa8Out.o4 h)) (popVec n (Csa8VecOut.vo4 tl))))
             (mul8 (add (popBit (Csa8Out.o8 h)) (popVec n (Csa8VecOut.vo8 tl)))))
        (add (add (mul4 (popBit (Csa8Out.o4 h))) (mul8 (popBit (Csa8Out.o8 h))))
             (add (mul4 (popVec n (Csa8VecOut.vo4 tl))) (mul8 (popVec n (Csa8VecOut.vo8 tl)))))
      rhs48 = compPath
        (cong (\ z -> add z (mul8 (add (popBit (Csa8Out.o8 h)) (popVec n (Csa8VecOut.vo8 tl)))))
              (mul4-add (popBit (Csa8Out.o4 h)) (popVec n (Csa8VecOut.vo4 tl))))
        (compPath (cong (add (add (mul4 (popBit (Csa8Out.o4 h))) (mul4 (popVec n (Csa8VecOut.vo4 tl)))))
                        (mul8-add (popBit (Csa8Out.o8 h)) (popVec n (Csa8VecOut.vo8 tl))))
          (add-swap-mid (mul4 (popBit (Csa8Out.o4 h))) (mul4 (popVec n (Csa8VecOut.vo4 tl)))
                        (mul8 (popBit (Csa8Out.o8 h))) (mul8 (popVec n (Csa8VecOut.vo8 tl)))))
      rhs248 : Path Nat
        (add (double (add (popBit (Csa8Out.o2 h)) (popVec n (Csa8VecOut.vo2 tl))))
             (add (mul4 (add (popBit (Csa8Out.o4 h)) (popVec n (Csa8VecOut.vo4 tl))))
                  (mul8 (add (popBit (Csa8Out.o8 h)) (popVec n (Csa8VecOut.vo8 tl))))))
        (add (add (double (popBit (Csa8Out.o2 h))) (add (mul4 (popBit (Csa8Out.o4 h))) (mul8 (popBit (Csa8Out.o8 h)))))
             (add (double (popVec n (Csa8VecOut.vo2 tl))) (add (mul4 (popVec n (Csa8VecOut.vo4 tl))) (mul8 (popVec n (Csa8VecOut.vo8 tl))))))
      rhs248 = compPath
        (cong (\ z -> add z (add (mul4 (add (popBit (Csa8Out.o4 h)) (popVec n (Csa8VecOut.vo4 tl))))
                                 (mul8 (add (popBit (Csa8Out.o8 h)) (popVec n (Csa8VecOut.vo8 tl))))))
              (double-add (popBit (Csa8Out.o2 h)) (popVec n (Csa8VecOut.vo2 tl))))
        (compPath (cong (add (add (double (popBit (Csa8Out.o2 h))) (double (popVec n (Csa8VecOut.vo2 tl))))) rhs48)
          (add-swap-mid (double (popBit (Csa8Out.o2 h))) (double (popVec n (Csa8VecOut.vo2 tl)))
                        (add (mul4 (popBit (Csa8Out.o4 h))) (mul8 (popBit (Csa8Out.o8 h))))
                        (add (mul4 (popVec n (Csa8VecOut.vo4 tl))) (mul8 (popVec n (Csa8VecOut.vo8 tl))))))
      rhsAll : Path Nat (csa8VecWeightedOut (suc n) (csa8VecStep (suc n) (mkPair o os) (mkPair t ts) (mkPair f fs)
                           (mkPair x0 xs0) (mkPair x1 xs1) (mkPair x2 xs2) (mkPair x3 xs3)
                           (mkPair x4 xs4) (mkPair x5 xs5) (mkPair x6 xs6) (mkPair x7 xs7)))
                        (add (csa8WeightedOut h) (csa8VecWeightedOut n tl))
      rhsAll = compPath (cong (add (add (popBit (Csa8Out.o1 h)) (popVec n (Csa8VecOut.vo1 tl)))) rhs248)
                 (add-swap-mid (popBit (Csa8Out.o1 h)) (popVec n (Csa8VecOut.vo1 tl))
                               (add (double (popBit (Csa8Out.o2 h))) (add (mul4 (popBit (Csa8Out.o4 h))) (mul8 (popBit (Csa8Out.o8 h)))))
                               (add (double (popVec n (Csa8VecOut.vo2 tl))) (add (mul4 (popVec n (Csa8VecOut.vo4 tl))) (mul8 (popVec n (Csa8VecOut.vo8 tl))))))
      midStep = compPath (cong (\ z -> add z (csa8VecWeightedIn n os ts fs xs0 xs1 xs2 xs3 xs4 xs5 xs6 xs7)) pHead)
                  (cong (add (csa8WeightedOut h)) pTail)
  in compPath lhsTrue (compPath midStep (sym rhsAll))
