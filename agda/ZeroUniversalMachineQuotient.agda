{-# OPTIONS --cubical --safe --guardedness #-}
module ZeroUniversalMachineQuotient where

open import Cubical.Foundations.Prelude

-- Pure 7-bit ASCII Cubical Agda Carrier-Indexed Universal Machine Quotient Axiom.
-- Upgrades ZeroUniversalMachineQuotient from unbounded Nat to exact finite-width
-- modular ring carriers:
--   - Word n        : exact Z/2^n Z (LSB-first bit-vector; Metal4 uses n=32, SIMD n=16)
--   - SplitWord n   : exact Z/2^(2n) Z as (lo, hi) limbs (x86-64/ARM64/Wasm32 use n=32)
--   - Ring subalgebra (Const, Add, Sub, Mul): exact projection homomorphism
--       pi(eval64(e, x)) == eval32(e, pi(x))
--   - K1 counterexamples: ushr1 and shl by 32 (&63 vs &31) are non-homomorphic
--   - K2 SIMD 8-of-32 poison invariance: lanes 8..31 arbitrary poison ignored when masked
--   - Carrier-indexed MachineSpec functor + Single Axiom + Cross-Machine + Memory Bounds
-- Zero postulates, zero holes, zero trustMe, --cubical --safe --guardedness verified.

_<>_ : {A : Type} {x y z : A} -> Path A x y -> Path A y z -> Path A x z
p <> q = subst (\u -> Path _ _ u) q p
infixr 30 _<>_

open import ZeroArm64MetalMachine using
  ( Bool ; false ; true
  ; Nat ; zero ; suc ; addN ; mulN ; leN ; eqN
  ; n0 ; n1 ; n2 ; n4 ; n8 ; n16 ; n32 ; n32768
  ; List ; nil ; cons ; appendL ; topStack
  )

data Empty : Type where

absurd : {A : Type} -> Empty -> A
absurd ()

data Unit : Type where
  tt : Unit

boolElim : {l : Level} {A : Type l} -> Bool -> A -> A -> A
boolElim true t _ = t
boolElim false _ f = f

true-ne-false : Path Bool true false -> Empty
true-ne-false p = subst (\b -> boolElim b Unit Empty) p tt

andB : Bool -> Bool -> Bool
andB true b = b
andB false _ = false

record Pair (A B : Type) : Type where
  no-eta-equality
  pattern
  constructor mkPair
  field
    fst : A
    snd : B

-- Exact subN and non-commutative mixing op over Nat (preserved for continuity).
subN : Nat -> Nat -> Nat
subN zero _ = zero
subN (suc m) zero = suc m
subN (suc m) (suc n) = subN m n

mixN : Nat -> Nat -> Nat
mixN a b = addN (mulN a n2) (subN b a)

selEqZero : Nat -> Nat -> Nat -> Nat
selEqZero zero a _ = a
selEqZero (suc _) _ b = b

-- ============================================================================
-- 1. Finite-Width Modular Binary Carriers: Word n (Z/2^n Z) & SplitWord n (Z/2^(2n) Z)
-- ============================================================================

data Bit : Type where
  b0 : Bit
  b1 : Bit

notBit : Bit -> Bit
notBit b0 = b1
notBit b1 = b0

eqBit : Bit -> Bit -> Bool
eqBit b0 b0 = true
eqBit b1 b1 = true
eqBit _ _ = false

-- Full adder returning (sumBit, carryOut).
fullAdd : Bit -> Bit -> Bit -> Pair Bit Bit
fullAdd b0 b0 b0 = mkPair b0 b0
fullAdd b0 b0 b1 = mkPair b1 b0
fullAdd b0 b1 b0 = mkPair b1 b0
fullAdd b0 b1 b1 = mkPair b0 b1
fullAdd b1 b0 b0 = mkPair b1 b0
fullAdd b1 b0 b1 = mkPair b0 b1
fullAdd b1 b1 b0 = mkPair b0 b1
fullAdd b1 b1 b1 = mkPair b1 b1

-- LSB-first fixed-width bit-vector of length n (exact carrier Z/2^n Z).
-- Recursive Pair family avoids Cubical UnsupportedIndexedMatch warnings completely.
Word : Nat -> Type
Word zero = Unit
Word (suc n) = Pair Bit (Word n)

wnil : Word zero
wnil = tt

wcons : {n : Nat} -> Bit -> Word n -> Word (suc n)
wcons = mkPair

zeroW : (n : Nat) -> Word n
zeroW zero = tt
zeroW (suc n) = mkPair b0 (zeroW n)

oneW : (n : Nat) -> Word n
oneW zero = tt
oneW (suc n) = mkPair b1 (zeroW n)

eqW : {n : Nat} -> Word n -> Word n -> Bool
eqW {zero} _ _ = true
eqW {suc _} (mkPair a as) (mkPair b bs) = andB (eqBit a b) (eqW as bs)

xorBit : Bit -> Bit -> Bit
xorBit b0 b = b
xorBit b1 b = notBit b

xorW : {n : Nat} -> Word n -> Word n -> Word n
xorW {zero} _ _ = tt
xorW {suc _} (mkPair a as) (mkPair b bs) = mkPair (xorBit a b) (xorW as bs)

addWCStep : {n : Nat} -> Bit -> Pair (Word n) Bit -> Pair (Word (suc n)) Bit
addWCStep s (mkPair rs c) = mkPair (mkPair s rs) c

mutual
  addWCSum : {n : Nat} -> Word n -> Word n -> Pair Bit Bit -> Pair (Word (suc n)) Bit
  addWCSum as bs (mkPair s c1) = addWCStep s (addWC c1 as bs)

  addWC : {n : Nat} -> Bit -> Word n -> Word n -> Pair (Word n) Bit
  addWC {zero} c _ _ = mkPair tt c
  addWC {suc _} c (mkPair a as) (mkPair b bs) = addWCSum as bs (fullAdd a b c)

addW : {n : Nat} -> Word n -> Word n -> Word n
addW a b = Pair.fst (addWC b0 a b)

-- Two's complement subtraction: a + (~b) + c.
subWC : {n : Nat} -> Bit -> Word n -> Word n -> Pair (Word n) Bit
subWC {zero} c _ _ = mkPair tt c
subWC {suc _} c (mkPair a as) (mkPair b bs) = subWCSum as bs (fullAdd a (notBit b) c)
  where
    subWCSum : {m : Nat} -> Word m -> Word m -> Pair Bit Bit -> Pair (Word (suc m)) Bit
    subWCSum x y (mkPair s c1) = addWCStep s (subWC c1 x y)

subW : {n : Nat} -> Word n -> Word n -> Word n
subW a b = Pair.fst (subWC b1 a b)

pushLsb : {n : Nat} -> Bit -> Word n -> Word n
pushLsb {zero} _ _ = tt
pushLsb {suc _} c (mkPair b bs) = mkPair c (pushLsb b bs)

pushLsbCarry : {n : Nat} -> Bit -> Word n -> Pair (Word n) Bit
pushLsbCarry {zero} c _ = mkPair tt c
pushLsbCarry {suc _} c (mkPair b bs) = addWCStep c (pushLsbCarry b bs)

fst-addWCStep : {n : Nat} -> (s : Bit) -> (rc : Pair (Word n) Bit)
  -> Path (Word (suc n)) (Pair.fst (addWCStep s rc)) (mkPair s (Pair.fst rc))
fst-addWCStep _ (mkPair _ _) = refl

proj-pushLsbCarry : {n : Nat} -> (c : Bit) -> (w : Word n)
  -> Path (Word n) (Pair.fst (pushLsbCarry c w)) (pushLsb c w)
proj-pushLsbCarry {zero} _ _ = refl
proj-pushLsbCarry {suc _} c (mkPair b bs) =
  fst-addWCStep c (pushLsbCarry b bs) <> cong (mkPair c) (proj-pushLsbCarry b bs)

popLsb : {n : Nat} -> Word n -> Bit -> Word n
popLsb {zero} _ _ = tt
popLsb {suc zero} _ hiIn = mkPair hiIn tt
popLsb {suc (suc _)} (mkPair _ (mkPair b bs)) hiIn =
  mkPair b (popLsb (mkPair b bs) hiIn)

lsbOf : {n : Nat} -> Word n -> Bit
lsbOf {zero} _ = b0
lsbOf {suc _} (mkPair b _) = b

ushr1W : {n : Nat} -> Word n -> Word n
ushr1W w = popLsb w b0

shl1W : {n : Nat} -> Word n -> Word n
shl1W w = pushLsb b0 w

mulLoopW : {n k : Nat} -> Word k -> Word n -> Word n
mulLoopW {n} {zero} _ _ = zeroW n
mulLoopW {k = suc _} (mkPair b0 bs) a = mulLoopW bs (shl1W a)
mulLoopW {k = suc _} (mkPair b1 bs) a = addW a (mulLoopW bs (shl1W a))

mulW : {n : Nat} -> Word n -> Word n -> Word n
mulW a b = mulLoopW b a

addWC-zero-r : {n : Nat} -> (a : Word n)
  -> Path (Pair (Word n) Bit) (addWC b0 a (zeroW n)) (mkPair a b0)
addWC-zero-r {zero} tt = refl
addWC-zero-r {suc _} (mkPair b0 as) = cong (addWCStep b0) (addWC-zero-r as)
addWC-zero-r {suc _} (mkPair b1 as) = cong (addWCStep b1) (addWC-zero-r as)

addW-zero-r : {n : Nat} -> (a : Word n) -> Path (Word n) (addW a (zeroW n)) a
addW-zero-r a = cong Pair.fst (addWC-zero-r a)

addWC-zero-l : {n : Nat} -> (a : Word n)
  -> Path (Pair (Word n) Bit) (addWC b0 (zeroW n) a) (mkPair a b0)
addWC-zero-l {zero} tt = refl
addWC-zero-l {suc _} (mkPair b0 as) = cong (addWCStep b0) (addWC-zero-l as)
addWC-zero-l {suc _} (mkPair b1 as) = cong (addWCStep b1) (addWC-zero-l as)

addW-zero-l : {n : Nat} -> (a : Word n) -> Path (Word n) (addW (zeroW n) a) a
addW-zero-l a = cong Pair.fst (addWC-zero-l a)

-- 2-limb modular carrier: SplitWord n == Z/2^(2n) Z with low limb projection pi.
record SplitWord (n : Nat) : Type where
  constructor mkSplit
  field
    lo : Word n
    hi : Word n

projLo : {n : Nat} -> SplitWord n -> Word n
projLo = SplitWord.lo

zeroS : (n : Nat) -> SplitWord n
zeroS n = mkSplit (zeroW n) (zeroW n)

oneS : (n : Nat) -> SplitWord n
oneS n = mkSplit (oneW n) (zeroW n)

addSStep : {n : Nat} -> Word n -> Word n -> Pair (Word n) Bit -> SplitWord n
addSStep ah bh (mkPair sl c) = mkSplit sl (Pair.fst (addWC c ah bh))

addS : {n : Nat} -> SplitWord n -> SplitWord n -> SplitWord n
addS (mkSplit al ah) (mkSplit bl bh) = addSStep ah bh (addWC b0 al bl)

subSStep : {n : Nat} -> Word n -> Word n -> Pair (Word n) Bit -> SplitWord n
subSStep ah bh (mkPair sl c) = mkSplit sl (Pair.fst (subWC c ah bh))

subS : {n : Nat} -> SplitWord n -> SplitWord n -> SplitWord n
subS (mkSplit al ah) (mkSplit bl bh) = subSStep ah bh (subWC b1 al bl)

xorS : {n : Nat} -> SplitWord n -> SplitWord n -> SplitWord n
xorS (mkSplit al ah) (mkSplit bl bh) = mkSplit (xorW al bl) (xorW ah bh)

shl1SStep : {n : Nat} -> Word n -> Pair (Word n) Bit -> SplitWord n
shl1SStep ah (mkPair nl c) = mkSplit nl (pushLsb c ah)

shl1S : {n : Nat} -> SplitWord n -> SplitWord n
shl1S (mkSplit al ah) = shl1SStep ah (pushLsbCarry b0 al)

ushr1S : {n : Nat} -> SplitWord n -> SplitWord n
ushr1S (mkSplit al ah) = mkSplit (popLsb al (lsbOf ah)) (popLsb ah b0)

mulLoopS : {n k : Nat} -> Word k -> SplitWord n -> SplitWord n
mulLoopS {n} {zero} _ _ = zeroS n
mulLoopS {k = suc _} (mkPair b0 bs) a = mulLoopS bs (shl1S a)
mulLoopS {k = suc _} (mkPair b1 bs) a = addS a (mulLoopS bs (shl1S a))

-- Exact Z/2^(2n) Z multiplication: (al + 2^n ah)(bl + 2^n bh) = a*bl + 2^n (al*bh).
mulS : {n : Nat} -> SplitWord n -> SplitWord n -> SplitWord n
mulS a (mkSplit bl bh) =
  let lowProd = mulLoopS bl a
      hiShift = mulLoopW bh (SplitWord.lo a)
  in mkSplit (SplitWord.lo lowProd) (addW (SplitWord.hi lowProd) hiShift)

proj-addS : {n : Nat} -> (a b : SplitWord n)
  -> Path (Word n) (projLo (addS a b)) (addW (projLo a) (projLo b))
proj-addS (mkSplit al ah) (mkSplit bl bh) = aux ah bh (addWC b0 al bl)
  where
    aux : {m : Nat} -> (x y : Word m) -> (p : Pair (Word m) Bit)
      -> Path (Word m) (projLo (addSStep x y p)) (Pair.fst p)
    aux _ _ (mkPair _ _) = refl

proj-subS : {n : Nat} -> (a b : SplitWord n)
  -> Path (Word n) (projLo (subS a b)) (subW (projLo a) (projLo b))
proj-subS (mkSplit al ah) (mkSplit bl bh) = aux ah bh (subWC b1 al bl)
  where
    aux : {m : Nat} -> (x y : Word m) -> (p : Pair (Word m) Bit)
      -> Path (Word m) (projLo (subSStep x y p)) (Pair.fst p)
    aux _ _ (mkPair _ _) = refl

proj-xorS : {n : Nat} -> (a b : SplitWord n)
  -> Path (Word n) (projLo (xorS a b)) (xorW (projLo a) (projLo b))
proj-xorS _ _ = refl

proj-shl1S : {n : Nat} -> (a : SplitWord n)
  -> Path (Word n) (projLo (shl1S a)) (shl1W (projLo a))
proj-shl1S (mkSplit al ah) = aux ah (pushLsbCarry b0 al) <> proj-pushLsbCarry b0 al
  where
    aux : {m : Nat} -> (x : Word m) -> (p : Pair (Word m) Bit)
      -> Path (Word m) (projLo (shl1SStep x p)) (Pair.fst p)
    aux _ (mkPair _ _) = refl

proj-mulLoopS : {n k : Nat} -> (b : Word k) -> (a : SplitWord n)
  -> Path (Word n) (projLo (mulLoopS b a)) (mulLoopW b (projLo a))
proj-mulLoopS {k = zero} _ _ = refl
proj-mulLoopS {k = suc _} (mkPair b0 bs) a =
  proj-mulLoopS bs (shl1S a) <> cong (mulLoopW bs) (proj-shl1S a)
proj-mulLoopS {k = suc _} (mkPair b1 bs) a =
  proj-addS a (mulLoopS bs (shl1S a))
  <> cong (addW (projLo a)) (proj-mulLoopS bs (shl1S a) <> cong (mulLoopW bs) (proj-shl1S a))

proj-mulS : {n : Nat} -> (a b : SplitWord n)
  -> Path (Word n) (projLo (mulS a b)) (mulW (projLo a) (projLo b))
proj-mulS a (mkSplit bl _) = proj-mulLoopS bl a

-- Concrete hardware carriers.
Word16 : Type
Word16 = Word n16

Word32 : Type
Word32 = Word n32

Word64 : Type
Word64 = SplitWord n32

-- Ring subalgebra IR shared between 64-bit targets and 32-bit Metal4 GPU.
data RingExpr (n : Nat) : Type where
  REConst : SplitWord n -> RingExpr n
  REArg0  : RingExpr n
  REArg1  : RingExpr n
  REAdd   : RingExpr n -> RingExpr n -> RingExpr n
  RESub   : RingExpr n -> RingExpr n -> RingExpr n
  REMul   : RingExpr n -> RingExpr n -> RingExpr n
  REXor   : RingExpr n -> RingExpr n -> RingExpr n

evalRingWide : {n : Nat} -> RingExpr n -> SplitWord n -> SplitWord n -> SplitWord n
evalRingWide (REConst k) _ _ = k
evalRingWide REArg0 p0 _ = p0
evalRingWide REArg1 _ p1 = p1
evalRingWide (REAdd a b) p0 p1 = addS (evalRingWide a p0 p1) (evalRingWide b p0 p1)
evalRingWide (RESub a b) p0 p1 = subS (evalRingWide a p0 p1) (evalRingWide b p0 p1)
evalRingWide (REMul a b) p0 p1 = mulS (evalRingWide a p0 p1) (evalRingWide b p0 p1)
evalRingWide (REXor a b) p0 p1 = xorS (evalRingWide a p0 p1) (evalRingWide b p0 p1)

evalRingNarrow : {n : Nat} -> RingExpr n -> Word n -> Word n -> Word n
evalRingNarrow (REConst k) _ _ = projLo k
evalRingNarrow REArg0 p0 _ = p0
evalRingNarrow REArg1 _ p1 = p1
evalRingNarrow (REAdd a b) p0 p1 = addW (evalRingNarrow a p0 p1) (evalRingNarrow b p0 p1)
evalRingNarrow (RESub a b) p0 p1 = subW (evalRingNarrow a p0 p1) (evalRingNarrow b p0 p1)
evalRingNarrow (REMul a b) p0 p1 = mulW (evalRingNarrow a p0 p1) (evalRingNarrow b p0 p1)
evalRingNarrow (REXor a b) p0 p1 = xorW (evalRingNarrow a p0 p1) (evalRingNarrow b p0 p1)

-- Generalized ring-projection homomorphism for ANY limb width n.
thm-ring-proj-homomorphic-gen : {n : Nat} -> (e : RingExpr n) -> (p0 p1 : SplitWord n)
  -> Path (Word n) (projLo (evalRingWide e p0 p1)) (evalRingNarrow e (projLo p0) (projLo p1))
thm-ring-proj-homomorphic-gen (REConst _) _ _ = refl
thm-ring-proj-homomorphic-gen REArg0 _ _ = refl
thm-ring-proj-homomorphic-gen REArg1 _ _ = refl
thm-ring-proj-homomorphic-gen (REAdd a b) p0 p1 =
  proj-addS (evalRingWide a p0 p1) (evalRingWide b p0 p1)
  <> cong (\x -> addW x (projLo (evalRingWide b p0 p1))) (thm-ring-proj-homomorphic-gen a p0 p1)
  <> cong (addW (evalRingNarrow a (projLo p0) (projLo p1))) (thm-ring-proj-homomorphic-gen b p0 p1)
thm-ring-proj-homomorphic-gen (RESub a b) p0 p1 =
  proj-subS (evalRingWide a p0 p1) (evalRingWide b p0 p1)
  <> cong (\x -> subW x (projLo (evalRingWide b p0 p1))) (thm-ring-proj-homomorphic-gen a p0 p1)
  <> cong (subW (evalRingNarrow a (projLo p0) (projLo p1))) (thm-ring-proj-homomorphic-gen b p0 p1)
thm-ring-proj-homomorphic-gen (REMul a b) p0 p1 =
  proj-mulS (evalRingWide a p0 p1) (evalRingWide b p0 p1)
  <> cong (\x -> mulW x (projLo (evalRingWide b p0 p1))) (thm-ring-proj-homomorphic-gen a p0 p1)
  <> cong (mulW (evalRingNarrow a (projLo p0) (projLo p1))) (thm-ring-proj-homomorphic-gen b p0 p1)
thm-ring-proj-homomorphic-gen (REXor a b) p0 p1 =
  cong (\x -> xorW x (projLo (evalRingWide b p0 p1))) (thm-ring-proj-homomorphic-gen a p0 p1)
  <> cong (xorW (evalRingNarrow a (projLo p0) (projLo p1))) (thm-ring-proj-homomorphic-gen b p0 p1)

-- Exact 64-bit -> 32-bit Metal4 ring projection homomorphism.
thm-ring-proj-homomorphic : (e : RingExpr n32) -> (p0 p1 : Word64)
  -> Path Word32 (projLo (evalRingWide e p0 p1)) (evalRingNarrow e (projLo p0) (projLo p1))
thm-ring-proj-homomorphic = thm-ring-proj-homomorphic-gen

-- K1 knockout 1: (lo=0, hi=1) >> 1 shifts hi LSB into lo MSB (0x8000_0000 /= 0).
thm-knockout-ushr-non-homomorphic :
  let x : Word64
      x = mkSplit (zeroW n32) (oneW n32)
  in Path Bool (eqW (projLo (ushr1S x)) (ushr1W (projLo x))) false
thm-knockout-ushr-non-homomorphic = refl

-- Shift masking helpers: 5-bit (& 31) for 32-bit Metal vs 6-bit (& 63) for 64-bit targets.
n5 : Nat
n5 = suc n4

n6 : Nat
n6 = suc n5

lowBitsNat : {n : Nat} -> Nat -> Word n -> Nat
lowBitsNat zero _ = zero
lowBitsNat {zero} (suc _) _ = zero
lowBitsNat {suc _} (suc m) (mkPair b0 bs) = mulN n2 (lowBitsNat m bs)
lowBitsNat {suc _} (suc m) (mkPair b1 bs) = suc (mulN n2 (lowBitsNat m bs))

shlIterW : {n : Nat} -> Nat -> Word n -> Word n
shlIterW zero w = w
shlIterW (suc k) w = shlIterW k (shl1W w)

shlIterS : {n : Nat} -> Nat -> SplitWord n -> SplitWord n
shlIterS zero w = w
shlIterS (suc k) w = shlIterS k (shl1S w)

shlMasked32 : Word32 -> Word32 -> Word32
shlMasked32 x amt = shlIterW (lowBitsNat n5 amt) x

shlMasked64 : Word64 -> Word64 -> Word64
shlMasked64 x amt = shlIterS (lowBitsNat n6 (projLo amt)) x

wAmt32 : Word32
wAmt32 = wcons b0 (wcons b0 (wcons b0 (wcons b0 (wcons b0 (wcons b1 (zeroW (subN n32 n6)))))))

-- K1 knockout 2: 1 << 32 under (& 63) gives lo = 0, while Metal (& 31) gives lo = 1.
thm-knockout-shl32-non-homomorphic :
  Path Bool
    (eqW (projLo (shlMasked64 (oneS n32) (mkSplit wAmt32 (zeroW n32))))
         (shlMasked32 (projLo (oneS n32)) wAmt32))
    false
thm-knockout-shl32-non-homomorphic = refl

-- ============================================================================
-- 2. K2: 8-of-32 Masked SIMD Horizontal Sum Poison Invariance (Word16 Lanes)
-- ============================================================================

Vec : Type -> Nat -> Type
Vec _ zero = Unit
Vec A (suc n) = Pair A (Vec A n)

vnil : {A : Type} -> Vec A zero
vnil = tt

vcons : {A : Type} {n : Nat} -> A -> Vec A n -> Vec A (suc n)
vcons = mkPair

appendV : {A : Type} {m k : Nat} -> Vec A m -> Vec A k -> Vec A (addN m k)
appendV {m = zero} _ ys = ys
appendV {m = suc _} (mkPair x xs) ys = mkPair x (appendV xs ys)

replicateV : {A : Type} -> (n : Nat) -> A -> Vec A n
replicateV zero _ = tt
replicateV (suc n) x = mkPair x (replicateV n x)

maskLaneG : {A : Type} -> A -> Nat -> Nat -> A -> A
maskLaneG z activeCount idx val = boolElim (leN (suc idx) activeCount) val z

sumMaskedFromG : {A : Type} {n : Nat} -> A -> (A -> A -> A) -> Nat -> Nat -> Vec A n -> A
sumMaskedFromG {n = zero} z _ _ _ _ = z
sumMaskedFromG {n = suc _} z add activeCount idx (mkPair x xs) =
  add (maskLaneG z activeCount idx x) (sumMaskedFromG z add activeCount (suc idx) xs)

sumMaskedFrom : {n : Nat} -> Nat -> Nat -> Vec Word16 n -> Word16
sumMaskedFrom = sumMaskedFromG (zeroW n16) addW

sumMasked8of32 : Vec Word16 n32 -> Word16
sumMasked8of32 = sumMaskedFrom n8 n0

sumUnmasked : {n : Nat} -> Vec Word16 n -> Word16
sumUnmasked {zero} _ = zeroW n16
sumUnmasked {suc _} (mkPair x xs) = addW x (sumUnmasked xs)

not-le-suc : (m n : Nat) -> Path Bool (leN (suc n) m) false -> Path Bool (leN (suc (suc n)) m) false
not-le-suc zero _ _ = refl
not-le-suc (suc _) zero p = absurd (true-ne-false p)
not-le-suc (suc m) (suc n) p = not-le-suc m n p

sumMaskedFromG-all-zero : {A : Type} {n : Nat} -> (z : A) -> (add : A -> A -> A)
  -> (addZL : (x : A) -> Path A (add z x) x)
  -> (active idx : Nat) -> (xs : Vec A n)
  -> Path Bool (leN (suc idx) active) false
  -> Path A (sumMaskedFromG z add active idx xs) z
sumMaskedFromG-all-zero {n = zero} _ _ _ _ _ _ _ = refl
sumMaskedFromG-all-zero {n = suc _} z add addZL active idx (mkPair x xs) outOfRange =
  cong (\b -> add (boolElim b x z) (sumMaskedFromG z add active (suc idx) xs)) outOfRange
  <> addZL (sumMaskedFromG z add active (suc idx) xs)
  <> sumMaskedFromG-all-zero z add addZL active (suc idx) xs (not-le-suc active idx outOfRange)

sumMaskedFromG-append-tail : {A : Type} {m k : Nat} -> (z : A) -> (add : A -> A -> A)
  -> (addZL : (x : A) -> Path A (add z x) x)
  -> (active idx : Nat) -> (pref : Vec A m) -> (t1 t2 : Vec A k)
  -> Path Bool (leN (suc (addN idx m)) active) false
  -> Path A (sumMaskedFromG z add active idx (appendV pref t1))
            (sumMaskedFromG z add active idx (appendV pref t2))
sumMaskedFromG-append-tail {m = zero} z add addZL active idx _ t1 t2 oor =
  let oor' = subst (\u -> Path Bool (leN (suc u) active) false) (addN-z idx) oor
  in sumMaskedFromG-all-zero z add addZL active idx t1 oor'
     <> sym (sumMaskedFromG-all-zero z add addZL active idx t2 oor')
  where
    addN-z : (u : Nat) -> Path Nat (addN u zero) u
    addN-z zero = refl
    addN-z (suc u) = cong suc (addN-z u)
sumMaskedFromG-append-tail {m = suc m} z add addZL active idx (mkPair x xs) t1 t2 oor =
  cong (add (maskLaneG z active idx x))
       (sumMaskedFromG-append-tail z add addZL active (suc idx) xs t1 t2 oor')
  where
    addN-s : (a b : Nat) -> Path Nat (addN a (suc b)) (addN (suc a) b)
    addN-s zero _ = refl
    addN-s (suc a) b = cong suc (addN-s a b)
    oor' = subst (\u -> Path Bool (leN (suc u) active) false) (addN-s idx m) oor

-- K2: For ANY 8 active lanes and ANY 24 poison lanes, masked sum equals zero-padded sum.
thm-simd-8of32-poison-invariant :
  (active : Vec Word16 n8) -> (poison : Vec Word16 n16) -> (poison2 : Vec Word16 n8)
  -> Path Word16
       (sumMasked8of32 (appendV active (appendV poison poison2)))
       (sumMasked8of32 (appendV active (replicateV (addN n16 n8) (zeroW n16))))
thm-simd-8of32-poison-invariant active poison poison2 =
  sumMaskedFromG-append-tail {Word16} {n8} {addN n16 n8}
    (zeroW n16) (addW {n16}) (addW-zero-l {n16}) n8 n0 active
    (appendV poison poison2) (replicateV (addN n16 n8) (zeroW n16)) refl

-- Concrete 16-bit signed max poison value 0x7FFF (15 ones + 0 MSB).
w16MaxPos : Word16
w16MaxPos =
  wcons b1 (wcons b1 (wcons b1 (wcons b1
  (wcons b1 (wcons b1 (wcons b1 (wcons b1
  (wcons b1 (wcons b1 (wcons b1 (wcons b1
  (wcons b1 (wcons b1 (wcons b1 (wcons b0 wnil)))))))))))))))

-- K2 concrete corollary: 0x7FFF poison in all 24 inactive lanes is completely ignored.
thm-simd-8of32-poison-7fff :
  (active : Vec Word16 n8)
  -> Path Word16
       (sumMasked8of32 (appendV active (replicateV (addN n16 n8) w16MaxPos)))
       (sumMasked8of32 (appendV active (replicateV (addN n16 n8) (zeroW n16))))
thm-simd-8of32-poison-7fff active =
  thm-simd-8of32-poison-invariant active (replicateV n16 w16MaxPos) (replicateV n8 w16MaxPos)

-- K2 negative knockout: unmasked sum DOES change when lane 8 holds poison = 0x7FFF.
thm-knockout-simd-unmasked-poison :
  let active = replicateV n8 (zeroW n16)
      poisonTail = vcons w16MaxPos (replicateV (subN (addN n16 n8) n1) (zeroW n16))
      zeroTail = replicateV (addN n16 n8) (zeroW n16)
  in Path Bool
       (eqW (sumUnmasked (appendV active poisonTail))
            (sumUnmasked (appendV active zeroTail)))
       false
thm-knockout-simd-unmasked-poison = refl

-- ============================================================================
-- 3. Carrier-Indexed Universal Machine Functor & Concrete Silicon Targets
-- ============================================================================

record CarrierAlg : Type1 where
  constructor mkCarrierAlg
  field
    Val  : Type
    zeroV : Val
    addV : Val -> Val -> Val
    subV : Val -> Val -> Val
    mulV : Val -> Val -> Val
    xorV : Val -> Val -> Val

record CarrierEnv (A : CarrierAlg) : Type where
  constructor mkCEnv
  field
    p0 : CarrierAlg.Val A
    p1 : CarrierAlg.Val A

data CarrierExpr (A : CarrierAlg) : Type where
  CEConst : CarrierAlg.Val A -> CarrierExpr A
  CEArg0  : CarrierExpr A
  CEArg1  : CarrierExpr A
  CEAdd   : CarrierExpr A -> CarrierExpr A -> CarrierExpr A
  CESub   : CarrierExpr A -> CarrierExpr A -> CarrierExpr A
  CEMul   : CarrierExpr A -> CarrierExpr A -> CarrierExpr A
  CEXor   : CarrierExpr A -> CarrierExpr A -> CarrierExpr A

evalCarrier : (A : CarrierAlg) -> CarrierExpr A -> CarrierEnv A -> CarrierAlg.Val A
evalCarrier _ (CEConst k) _ = k
evalCarrier _ CEArg0 env = CarrierEnv.p0 env
evalCarrier _ CEArg1 env = CarrierEnv.p1 env
evalCarrier A (CEAdd a b) env = CarrierAlg.addV A (evalCarrier A a env) (evalCarrier A b env)
evalCarrier A (CESub a b) env = CarrierAlg.subV A (evalCarrier A a env) (evalCarrier A b env)
evalCarrier A (CEMul a b) env = CarrierAlg.mulV A (evalCarrier A a env) (evalCarrier A b env)
evalCarrier A (CEXor a b) env = CarrierAlg.xorV A (evalCarrier A a env) (evalCarrier A b env)

topVal : {A : Type} -> A -> List A -> A
topVal z nil = z
topVal _ (cons x _) = x

record MachineSpec (A : CarrierAlg) : Type1 where
  constructor mkMachineSpec
  field
    Op       : Type
    State    : Type
    initSt   : State
    getStack : State -> List (CarrierAlg.Val A)
    memCap   : Nat
    stepOp   : Op -> CarrierEnv A -> State -> State
    opConst  : CarrierAlg.Val A -> Op
    opArg0   : Op
    opArg1   : Op
    opAdd    : Op
    opSub    : Op
    opMul    : Op
    opXor    : Op
    lawConst : (k : CarrierAlg.Val A) -> (env : CarrierEnv A) -> (st : State)
      -> Path (List (CarrierAlg.Val A)) (getStack (stepOp (opConst k) env st)) (cons k (getStack st))
    lawArg0  : (env : CarrierEnv A) -> (st : State)
      -> Path (List (CarrierAlg.Val A)) (getStack (stepOp opArg0 env st)) (cons (CarrierEnv.p0 env) (getStack st))
    lawArg1  : (env : CarrierEnv A) -> (st : State)
      -> Path (List (CarrierAlg.Val A)) (getStack (stepOp opArg1 env st)) (cons (CarrierEnv.p1 env) (getStack st))
    lawAdd   : (a b : CarrierAlg.Val A) -> (rest : List (CarrierAlg.Val A)) -> (env : CarrierEnv A) -> (st : State)
      -> Path (List (CarrierAlg.Val A)) (getStack st) (cons b (cons a rest))
      -> Path (List (CarrierAlg.Val A)) (getStack (stepOp opAdd env st)) (cons (CarrierAlg.addV A a b) rest)
    lawSub   : (a b : CarrierAlg.Val A) -> (rest : List (CarrierAlg.Val A)) -> (env : CarrierEnv A) -> (st : State)
      -> Path (List (CarrierAlg.Val A)) (getStack st) (cons b (cons a rest))
      -> Path (List (CarrierAlg.Val A)) (getStack (stepOp opSub env st)) (cons (CarrierAlg.subV A a b) rest)
    lawMul   : (a b : CarrierAlg.Val A) -> (rest : List (CarrierAlg.Val A)) -> (env : CarrierEnv A) -> (st : State)
      -> Path (List (CarrierAlg.Val A)) (getStack st) (cons b (cons a rest))
      -> Path (List (CarrierAlg.Val A)) (getStack (stepOp opMul env st)) (cons (CarrierAlg.mulV A a b) rest)
    lawXor   : (a b : CarrierAlg.Val A) -> (rest : List (CarrierAlg.Val A)) -> (env : CarrierEnv A) -> (st : State)
      -> Path (List (CarrierAlg.Val A)) (getStack st) (cons b (cons a rest))
      -> Path (List (CarrierAlg.Val A)) (getStack (stepOp opXor env st)) (cons (CarrierAlg.xorV A a b) rest)

runMachine : {A : CarrierAlg} -> (M : MachineSpec A) -> List (MachineSpec.Op M)
  -> CarrierEnv A -> MachineSpec.State M -> MachineSpec.State M
runMachine _ nil _ st = st
runMachine M (cons op ops) env st = runMachine M ops env (MachineSpec.stepOp M op env st)

thm-universal-run-append : {A : CarrierAlg} -> (M : MachineSpec A)
  -> (p1 p2 : List (MachineSpec.Op M)) -> (env : CarrierEnv A) -> (st : MachineSpec.State M)
  -> Path (MachineSpec.State M)
       (runMachine M (appendL p1 p2) env st)
       (runMachine M p2 env (runMachine M p1 env st))
thm-universal-run-append _ nil _ _ _ = refl
thm-universal-run-append M (cons op ops) p2 env st =
  thm-universal-run-append M ops p2 env (MachineSpec.stepOp M op env st)

compileUniversal : {A : CarrierAlg} -> (M : MachineSpec A) -> CarrierExpr A -> List (MachineSpec.Op M)
compileUniversal M (CEConst k) = cons (MachineSpec.opConst M k) nil
compileUniversal M CEArg0 = cons (MachineSpec.opArg0 M) nil
compileUniversal M CEArg1 = cons (MachineSpec.opArg1 M) nil
compileUniversal M (CEAdd a b) =
  appendL (compileUniversal M a) (appendL (compileUniversal M b) (cons (MachineSpec.opAdd M) nil))
compileUniversal M (CESub a b) =
  appendL (compileUniversal M a) (appendL (compileUniversal M b) (cons (MachineSpec.opSub M) nil))
compileUniversal M (CEMul a b) =
  appendL (compileUniversal M a) (appendL (compileUniversal M b) (cons (MachineSpec.opMul M) nil))
compileUniversal M (CEXor a b) =
  appendL (compileUniversal M a) (appendL (compileUniversal M b) (cons (MachineSpec.opXor M) nil))

binStepProof : {A : CarrierAlg} -> (M : MachineSpec A)
  -> (op : MachineSpec.Op M) -> (f : CarrierAlg.Val A -> CarrierAlg.Val A -> CarrierAlg.Val A)
  -> (a b : CarrierExpr A) -> (env : CarrierEnv A) -> (st : MachineSpec.State M)
  -> Path (List (CarrierAlg.Val A))
       (MachineSpec.getStack M (runMachine M (compileUniversal M a) env st))
       (cons (evalCarrier A a env) (MachineSpec.getStack M st))
  -> ((st1 : MachineSpec.State M) -> Path (List (CarrierAlg.Val A))
       (MachineSpec.getStack M (runMachine M (compileUniversal M b) env st1))
       (cons (evalCarrier A b env) (MachineSpec.getStack M st1)))
  -> ((va vb : CarrierAlg.Val A) -> (rest : List (CarrierAlg.Val A)) -> (s : MachineSpec.State M)
       -> Path (List (CarrierAlg.Val A)) (MachineSpec.getStack M s) (cons vb (cons va rest))
       -> Path (List (CarrierAlg.Val A)) (MachineSpec.getStack M (MachineSpec.stepOp M op env s)) (cons (f va vb) rest))
  -> Path (List (CarrierAlg.Val A))
       (MachineSpec.getStack M (runMachine M (appendL (compileUniversal M a) (appendL (compileUniversal M b) (cons op nil))) env st))
       (cons (f (evalCarrier A a env) (evalCarrier A b env)) (MachineSpec.getStack M st))
binStepProof {A} M op f a b env st ihA ihB law =
  let pA = compileUniversal M a
      pB = compileUniversal M b
      st1 = runMachine M pA env st
      st2 = runMachine M pB env st1
      s1 = thm-universal-run-append M pA (appendL pB (cons op nil)) env st
      s2 = thm-universal-run-append M pB (cons op nil) env st1
      eq2 = ihB st1 <> cong (cons (evalCarrier A b env)) ihA
  in cong (MachineSpec.getStack M) (s1 <> s2)
     <> law (evalCarrier A a env) (evalCarrier A b env) (MachineSpec.getStack M st) st2 eq2

thm-universal-compile-stack : {A : CarrierAlg} -> (M : MachineSpec A) -> (e : CarrierExpr A)
  -> (env : CarrierEnv A) -> (st : MachineSpec.State M)
  -> Path (List (CarrierAlg.Val A))
       (MachineSpec.getStack M (runMachine M (compileUniversal M e) env st))
       (cons (evalCarrier A e env) (MachineSpec.getStack M st))
thm-universal-compile-stack M (CEConst k) env st = MachineSpec.lawConst M k env st
thm-universal-compile-stack M CEArg0 env st = MachineSpec.lawArg0 M env st
thm-universal-compile-stack M CEArg1 env st = MachineSpec.lawArg1 M env st
thm-universal-compile-stack {A} M (CEAdd a b) env st =
  binStepProof M (MachineSpec.opAdd M) (CarrierAlg.addV A) a b env st
    (thm-universal-compile-stack M a env st)
    (\st1 -> thm-universal-compile-stack M b env st1)
    (\va vb r s eq -> MachineSpec.lawAdd M va vb r env s eq)
thm-universal-compile-stack {A} M (CESub a b) env st =
  binStepProof M (MachineSpec.opSub M) (CarrierAlg.subV A) a b env st
    (thm-universal-compile-stack M a env st)
    (\st1 -> thm-universal-compile-stack M b env st1)
    (\va vb r s eq -> MachineSpec.lawSub M va vb r env s eq)
thm-universal-compile-stack {A} M (CEMul a b) env st =
  binStepProof M (MachineSpec.opMul M) (CarrierAlg.mulV A) a b env st
    (thm-universal-compile-stack M a env st)
    (\st1 -> thm-universal-compile-stack M b env st1)
    (\va vb r s eq -> MachineSpec.lawMul M va vb r env s eq)
thm-universal-compile-stack {A} M (CEXor a b) env st =
  binStepProof M (MachineSpec.opXor M) (CarrierAlg.xorV A) a b env st
    (thm-universal-compile-stack M a env st)
    (\st1 -> thm-universal-compile-stack M b env st1)
    (\va vb r s eq -> MachineSpec.lawXor M va vb r env s eq)

execUniversal : {A : CarrierAlg} -> (M : MachineSpec A) -> List (MachineSpec.Op M)
  -> CarrierEnv A -> CarrierAlg.Val A
execUniversal {A} M prog env =
  topVal (CarrierAlg.zeroV A) (MachineSpec.getStack M (runMachine M prog env (MachineSpec.initSt M)))

thm-universal-single-axiom : {A : CarrierAlg} -> (M : MachineSpec A)
  -> (e : CarrierExpr A) -> (env : CarrierEnv A)
  -> Path (CarrierAlg.Val A) (execUniversal M (compileUniversal M e) env) (evalCarrier A e env)
thm-universal-single-axiom {A} M e env =
  cong (topVal (CarrierAlg.zeroV A)) (thm-universal-compile-stack M e env (MachineSpec.initSt M))

thm-universal-cross-machine : {A : CarrierAlg} -> (M1 M2 : MachineSpec A)
  -> (e : CarrierExpr A) -> (env : CarrierEnv A)
  -> Path (CarrierAlg.Val A)
       (execUniversal M1 (compileUniversal M1 e) env)
       (execUniversal M2 (compileUniversal M2 e) env)
thm-universal-cross-machine M1 M2 e env =
  thm-universal-single-axiom M1 e env <> sym (thm-universal-single-axiom M2 e env)

universalMemSafe : {A : CarrierAlg} -> (M : MachineSpec A) -> Nat -> Nat -> Bool
universalMemSafe M off width = leN (addN off width) (MachineSpec.memCap M)

thm-universal-mem-zero-safe : {A : CarrierAlg} -> (M : MachineSpec A)
  -> Path Bool (universalMemSafe M n0 (MachineSpec.memCap M)) true
thm-universal-mem-zero-safe M = refl-le (MachineSpec.memCap M)
  where
    refl-le : (n : Nat) -> Path Bool (leN n n) true
    refl-le zero = refl
    refl-le (suc n) = refl-le n

thm-universal-mem-oob-traps : {A : CarrierAlg} -> (M : MachineSpec A)
  -> Path Bool (universalMemSafe M (suc (MachineSpec.memCap M)) n0) false
thm-universal-mem-oob-traps M = oob-le (MachineSpec.memCap M)
  where
    oob-le : (n : Nat) -> Path Bool (leN (addN (suc n) zero) n) false
    oob-le zero = refl
    oob-le (suc n) = oob-le n

-- Concrete finite-width ring carriers for the 4 silicon targets.
Ring64Alg : CarrierAlg
Ring64Alg = mkCarrierAlg Word64 (zeroS n32) addS subS mulS xorS

Ring32Alg : CarrierAlg
Ring32Alg = mkCarrierAlg Word32 (zeroW n32) addW subW mulW xorW

data CoreOp (V : Type) : Type where
  CConst : V -> CoreOp V
  CArg0  : CoreOp V
  CArg1  : CoreOp V
  CAdd   : CoreOp V
  CSub   : CoreOp V
  CMul   : CoreOp V
  CXor   : CoreOp V

stepCore : (A : CarrierAlg) -> CoreOp (CarrierAlg.Val A) -> CarrierEnv A
  -> List (CarrierAlg.Val A) -> List (CarrierAlg.Val A)
stepCore _ (CConst k) _ stk = cons k stk
stepCore _ CArg0 env stk = cons (CarrierEnv.p0 env) stk
stepCore _ CArg1 env stk = cons (CarrierEnv.p1 env) stk
stepCore A CAdd _ (cons b (cons a r)) = cons (CarrierAlg.addV A a b) r
stepCore _ CAdd _ s = s
stepCore A CSub _ (cons b (cons a r)) = cons (CarrierAlg.subV A a b) r
stepCore _ CSub _ s = s
stepCore A CMul _ (cons b (cons a r)) = cons (CarrierAlg.mulV A a b) r
stepCore _ CMul _ s = s
stepCore A CXor _ (cons b (cons a r)) = cons (CarrierAlg.xorV A a b) r
stepCore _ CXor _ s = s

mkTargetMachine : (A : CarrierAlg) -> Nat -> MachineSpec A
mkTargetMachine A cap = mkMachineSpec
  (CoreOp (CarrierAlg.Val A)) (List (CarrierAlg.Val A)) nil (\s -> s) cap (stepCore A)
  CConst CArg0 CArg1 CAdd CSub CMul CXor
  (\_ _ _ -> refl)
  (\_ _ -> refl)
  (\_ _ -> refl)
  (\_ _ _ env _ eq -> cong (stepCore A CAdd env) eq)
  (\_ _ _ env _ eq -> cong (stepCore A CSub env) eq)
  (\_ _ _ env _ eq -> cong (stepCore A CMul env) eq)
  (\_ _ _ env _ eq -> cong (stepCore A CXor env) eq)

X86_64Machine : MachineSpec Ring64Alg
X86_64Machine = mkTargetMachine Ring64Alg (mulN n4 n32768)

Arm64NeonMachine : MachineSpec Ring64Alg
Arm64NeonMachine = mkTargetMachine Ring64Alg (mulN n4 n32768)

Wasm32SimdMachine : MachineSpec Ring64Alg
Wasm32SimdMachine = mkTargetMachine Ring64Alg (addN n32768 n32768)

Metal4GpuMachine : MachineSpec Ring32Alg
Metal4GpuMachine = mkTargetMachine Ring32Alg n32768

lowerRing64 : RingExpr n32 -> CarrierExpr Ring64Alg
lowerRing64 (REConst k) = CEConst k
lowerRing64 REArg0 = CEArg0
lowerRing64 REArg1 = CEArg1
lowerRing64 (REAdd a b) = CEAdd (lowerRing64 a) (lowerRing64 b)
lowerRing64 (RESub a b) = CESub (lowerRing64 a) (lowerRing64 b)
lowerRing64 (REMul a b) = CEMul (lowerRing64 a) (lowerRing64 b)
lowerRing64 (REXor a b) = CEXor (lowerRing64 a) (lowerRing64 b)

lowerRing32 : RingExpr n32 -> CarrierExpr Ring32Alg
lowerRing32 (REConst k) = CEConst (projLo k)
lowerRing32 REArg0 = CEArg0
lowerRing32 REArg1 = CEArg1
lowerRing32 (REAdd a b) = CEAdd (lowerRing32 a) (lowerRing32 b)
lowerRing32 (RESub a b) = CESub (lowerRing32 a) (lowerRing32 b)
lowerRing32 (REMul a b) = CEMul (lowerRing32 a) (lowerRing32 b)
lowerRing32 (REXor a b) = CEXor (lowerRing32 a) (lowerRing32 b)

evalLower64 : (e : RingExpr n32) -> (p0 p1 : Word64)
  -> Path Word64 (evalCarrier Ring64Alg (lowerRing64 e) (mkCEnv p0 p1)) (evalRingWide e p0 p1)
evalLower64 (REConst _) _ _ = refl
evalLower64 REArg0 _ _ = refl
evalLower64 REArg1 _ _ = refl
evalLower64 (REAdd a b) p0 p1 =
  cong (\x -> addS x (evalCarrier Ring64Alg (lowerRing64 b) (mkCEnv p0 p1))) (evalLower64 a p0 p1)
  <> cong (addS (evalRingWide a p0 p1)) (evalLower64 b p0 p1)
evalLower64 (RESub a b) p0 p1 =
  cong (\x -> subS x (evalCarrier Ring64Alg (lowerRing64 b) (mkCEnv p0 p1))) (evalLower64 a p0 p1)
  <> cong (subS (evalRingWide a p0 p1)) (evalLower64 b p0 p1)
evalLower64 (REMul a b) p0 p1 =
  cong (\x -> mulS x (evalCarrier Ring64Alg (lowerRing64 b) (mkCEnv p0 p1))) (evalLower64 a p0 p1)
  <> cong (mulS (evalRingWide a p0 p1)) (evalLower64 b p0 p1)
evalLower64 (REXor a b) p0 p1 =
  cong (\x -> xorS x (evalCarrier Ring64Alg (lowerRing64 b) (mkCEnv p0 p1))) (evalLower64 a p0 p1)
  <> cong (xorS (evalRingWide a p0 p1)) (evalLower64 b p0 p1)

evalLower32 : (e : RingExpr n32) -> (p0 p1 : Word32)
  -> Path Word32 (evalCarrier Ring32Alg (lowerRing32 e) (mkCEnv p0 p1)) (evalRingNarrow e p0 p1)
evalLower32 (REConst _) _ _ = refl
evalLower32 REArg0 _ _ = refl
evalLower32 REArg1 _ _ = refl
evalLower32 (REAdd a b) p0 p1 =
  cong (\x -> addW x (evalCarrier Ring32Alg (lowerRing32 b) (mkCEnv p0 p1))) (evalLower32 a p0 p1)
  <> cong (addW (evalRingNarrow a p0 p1)) (evalLower32 b p0 p1)
evalLower32 (RESub a b) p0 p1 =
  cong (\x -> subW x (evalCarrier Ring32Alg (lowerRing32 b) (mkCEnv p0 p1))) (evalLower32 a p0 p1)
  <> cong (subW (evalRingNarrow a p0 p1)) (evalLower32 b p0 p1)
evalLower32 (REMul a b) p0 p1 =
  cong (\x -> mulW x (evalCarrier Ring32Alg (lowerRing32 b) (mkCEnv p0 p1))) (evalLower32 a p0 p1)
  <> cong (mulW (evalRingNarrow a p0 p1)) (evalLower32 b p0 p1)
evalLower32 (REXor a b) p0 p1 =
  cong (\x -> xorW x (evalCarrier Ring32Alg (lowerRing32 b) (mkCEnv p0 p1))) (evalLower32 a p0 p1)
  <> cong (xorW (evalRingNarrow a p0 p1)) (evalLower32 b p0 p1)

-- 64-bit cross-machine commutation: X86_64 == ARM64+NEON == Wasm32 (Z/2^64 Z).
thm-x86-arm64-commute : (e : CarrierExpr Ring64Alg) -> (env : CarrierEnv Ring64Alg)
  -> Path Word64 (execUniversal X86_64Machine (compileUniversal X86_64Machine e) env)
                 (execUniversal Arm64NeonMachine (compileUniversal Arm64NeonMachine e) env)
thm-x86-arm64-commute = thm-universal-cross-machine X86_64Machine Arm64NeonMachine

thm-arm64-wasm32-commute : (e : CarrierExpr Ring64Alg) -> (env : CarrierEnv Ring64Alg)
  -> Path Word64 (execUniversal Arm64NeonMachine (compileUniversal Arm64NeonMachine e) env)
                 (execUniversal Wasm32SimdMachine (compileUniversal Wasm32SimdMachine e) env)
thm-arm64-wasm32-commute = thm-universal-cross-machine Arm64NeonMachine Wasm32SimdMachine

-- Cross-width ring commutation: pi(exec64(ARM64, e)) == exec32(Metal4, e).
thm-arm64-metal4-ring-commute : (e : RingExpr n32) -> (p0 p1 : Word64)
  -> Path Word32
       (projLo (execUniversal Arm64NeonMachine (compileUniversal Arm64NeonMachine (lowerRing64 e)) (mkCEnv p0 p1)))
       (execUniversal Metal4GpuMachine (compileUniversal Metal4GpuMachine (lowerRing32 e)) (mkCEnv (projLo p0) (projLo p1)))
thm-arm64-metal4-ring-commute e p0 p1 =
  cong projLo (thm-universal-single-axiom Arm64NeonMachine (lowerRing64 e) (mkCEnv p0 p1) <> evalLower64 e p0 p1)
  <> thm-ring-proj-homomorphic e p0 p1
  <> sym (thm-universal-single-axiom Metal4GpuMachine (lowerRing32 e) (mkCEnv (projLo p0) (projLo p1)) <> evalLower32 e (projLo p0) (projLo p1))

-- Non-commutative mixing knockout (preserved).
thm-knockout-mix-noncommutative :
  Path Bool (eqN (mixN n4 n1) (mixN n1 n4)) false
thm-knockout-mix-noncommutative = refl
