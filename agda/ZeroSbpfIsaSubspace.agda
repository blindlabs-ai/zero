{-# OPTIONS --cubical --safe --guardedness #-}
module ZeroSbpfIsaSubspace where

open import Cubical.Foundations.Prelude

-- Pure 7-bit ASCII Cubical Agda formalization of Solana sBPF ISA invariants:
--   1. Fixed 8-byte instruction slot encoding (16 bytes for LDDW 0x18).
--   2. Register subspace r0..r10 with read-only frame pointer r10.
--   3. 512-byte stack-frame cap and negative-offset stack-access bounds.
--   4. Jump-target bounds, LDDW mid-pair rejection, and backward-branch gate.
--   5. Monotonic Agave CU cost model under sequential instruction composition.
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

mulN : Nat -> Nat -> Nat
mulN zero    _ = zero
mulN (suc m) n = addN n (mulN m n)

leN : Nat -> Nat -> Bool
leN zero    _       = true
leN (suc _) zero    = false
leN (suc m) (suc n) = leN m n

ltN : Nat -> Nat -> Bool
ltN zero    (suc _) = true
ltN (suc m) (suc n) = ltN m n
ltN _       zero    = false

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

-- Small numeric constants
n0 n1 n2 n4 n8 n9 n10 n11 n16 n100 n512 n520 : Nat
n0   = zero
n1   = suc n0
n2   = suc n1
n4   = addN n2 n2
n8   = addN n4 n4
n9   = suc n8
n10  = suc n9
n11  = suc n10
n16  = addN n8 n8
n100 = mulN n10 n10
n512 = mulN n8 (mulN n8 n8)
n520 = addN n512 n8

-- ---------------------------------------------------------------------------
-- 1. 8-byte instruction slot encoding (16 bytes for LDDW)
-- ---------------------------------------------------------------------------

insnByteLen : (isLddw : Bool) -> Nat
insnByteLen false = n8
insnByteLen true  = n16

isMult8 : Nat -> Bool
isMult8 zero = true
isMult8 (suc (suc (suc (suc (suc (suc (suc (suc k)))))))) = isMult8 k
isMult8 _ = false

thm-single-insn-8B : Path Nat (insnByteLen false) n8
thm-single-insn-8B = refl

thm-lddw-insn-16B : Path Nat (insnByteLen true) n16
thm-lddw-insn-16B = refl

thm-insn-mult8 : (isLddw : Bool) -> Path Bool (isMult8 (insnByteLen isLddw)) true
thm-insn-mult8 false = refl
thm-insn-mult8 true  = refl

-- ---------------------------------------------------------------------------
-- 2. Register subspace r0..r10 with read-only frame pointer r10
-- ---------------------------------------------------------------------------

validReg : Nat -> Bool
validReg r = ltN r n11

canWriteReg : Nat -> Bool
canWriteReg r = andB (validReg r) (ltN r n10)

thm-r0-writable : Path Bool (canWriteReg n0) true
thm-r0-writable = refl

thm-r9-writable : Path Bool (canWriteReg n9) true
thm-r9-writable = refl

thm-r10-valid-read : Path Bool (validReg n10) true
thm-r10-valid-read = refl

-- Negative knockout: writes to read-only frame pointer r10 are rejected.
thm-r10-write-rejected : Path Bool (canWriteReg n10) true -> Empty
thm-r10-write-rejected = false-neq-true

-- Negative knockout: out-of-range register r11 is rejected.
thm-r11-rejected : Path Bool (validReg n11) true -> Empty
thm-r11-rejected = false-neq-true

-- ---------------------------------------------------------------------------
-- 3. 512-byte stack-frame cap and negative-offset access bounds
-- ---------------------------------------------------------------------------

frameOk : Nat -> Bool
frameOk bytes = leN bytes n512

-- Stack slot access measured as positive distance below r10:
-- address is [r10 - negOff .. r10 - negOff + sz), valid iff
-- 0 < sz, sz <= negOff, and negOff <= 512.
stackAccessOk : (negOff sz : Nat) -> Bool
stackAccessOk negOff sz =
  andB (ltN n0 sz) (andB (leN sz negOff) (leN negOff n512))

-- Frame validity composes conjunctively (matches symplectic-swarm u_lem_7).
frameSeqOk : Bool -> Bool -> Bool
frameSeqOk = andB

thm-frame-seq-law : (a b : Nat) ->
  Path Bool (frameSeqOk (frameOk a) (frameOk b)) (andB (frameOk a) (frameOk b))
thm-frame-seq-law _ _ = refl

thm-frame-512-ok : Path Bool (frameOk n512) true
thm-frame-512-ok = refl

-- Negative knockout: 520-byte frame exceeds Solana's 512-byte cap.
thm-frame-520-rejected : Path Bool (frameOk n520) true -> Empty
thm-frame-520-rejected = false-neq-true

thm-stack-slot-512-8B-ok : Path Bool (stackAccessOk n512 n8) true
thm-stack-slot-512-8B-ok = refl

-- Negative knockout: writing at r10 - 0 (above/at frame top) is rejected.
thm-stack-zero-off-rejected : Path Bool (stackAccessOk n0 n8) true -> Empty
thm-stack-zero-off-rejected = false-neq-true

-- Negative knockout: 8-byte write at r10 - 4 overflows frame top.
thm-stack-overflow-top-rejected : Path Bool (stackAccessOk n4 n8) true -> Empty
thm-stack-overflow-top-rejected = false-neq-true

-- ---------------------------------------------------------------------------
-- 4. Jump target validity & backward-branch guard
-- ---------------------------------------------------------------------------

data EdgeKind : Type where
  Forward   : EdgeKind
  Backward  : EdgeKind

jumpTargetOk :
  (target codeLen : Nat) ->
  (landsInLddwHi : Bool) ->
  (edge : EdgeKind) ->
  (hasBoundedCounter : Bool) ->
  Bool
jumpTargetOk target codeLen landsInLddwHi Forward _ =
  andB (ltN target codeLen) (notB landsInLddwHi)
jumpTargetOk target codeLen landsInLddwHi Backward hasBound =
  andB (andB (ltN target codeLen) (notB landsInLddwHi)) hasBound

thm-fwd-jump-ok : Path Bool (jumpTargetOk n4 n8 false Forward false) true
thm-fwd-jump-ok = refl

-- Negative knockouts: OOB jump, LDDW mid-pair jump, unguarded backward branch.
thm-oob-jump-rejected :
  Path Bool (jumpTargetOk n8 n8 false Forward false) true -> Empty
thm-oob-jump-rejected = false-neq-true

thm-lddw-mid-jump-rejected :
  Path Bool (jumpTargetOk n2 n8 true Forward false) true -> Empty
thm-lddw-mid-jump-rejected = false-neq-true

thm-unguarded-backedge-rejected :
  Path Bool (jumpTargetOk n1 n8 false Backward false) true -> Empty
thm-unguarded-backedge-rejected = false-neq-true

thm-bounded-loop-accepted :
  Path Bool (jumpTargetOk n1 n8 false Backward true) true
thm-bounded-loop-accepted = refl

-- ---------------------------------------------------------------------------
-- 5. Monotonic Agave CU cost model
-- ---------------------------------------------------------------------------

cuCost : (isSyscall : Bool) -> Nat
cuCost false = n1
cuCost true  = n100

cuSeq : Nat -> Nat -> Nat
cuSeq = addN

leN-zero-r : (a : Nat) -> Path Bool (leN a (addN a zero)) true
leN-zero-r zero    = refl
leN-zero-r (suc a) = leN-zero-r a

leN-add-suc : (a b : Nat) -> Path Bool (leN a (addN a b)) true
leN-add-suc zero    _ = refl
leN-add-suc (suc a) b = leN-add-suc a b

thm-cu-monotone : (a b : Nat) -> Path Bool (leN a (cuSeq a b)) true
thm-cu-monotone = leN-add-suc

thm-cu-loop-monotone : (base body trip : Nat) ->
  Path Bool (leN base (cuSeq base (mulN trip body))) true
thm-cu-loop-monotone base body trip = leN-add-suc base (mulN trip body)

thm-syscall-dominates-insn : Path Bool (ltN (cuCost false) (cuCost true)) true
thm-syscall-dominates-insn = refl

addN-assoc : (a b c : Nat) ->
  Path Nat (addN (addN a b) c) (addN a (addN b c))
addN-assoc zero    _ _ = refl
addN-assoc (suc a) b c = cong suc (addN-assoc a b c)

thm-cu-seq-assoc : (a b c : Nat) ->
  Path Nat (cuSeq (cuSeq a b) c) (cuSeq a (cuSeq b c))
thm-cu-seq-assoc = addN-assoc
