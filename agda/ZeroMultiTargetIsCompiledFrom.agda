{-# OPTIONS --cubical --safe --guardedness #-}
module ZeroMultiTargetIsCompiledFrom where

open import Cubical.Foundations.Prelude

-- End-to-end Multi-Target IsCompiledFrom refinement and cross-target
-- bit-exact transitivity in Cubical Agda.
-- Pure 7-bit ASCII, zero postulates, zero trustMe, zero holes,
-- verified under --cubical --safe --guardedness.
--
-- Theorems proven:
--   1. thm-cross-target-bit-exact-parity: if IsCompiledFrom t1 eval b1 sem and
--      IsCompiledFrom t2 eval b2 sem, then Path Val (eval t1 b1) (eval t2 b2).
--      Extended to all 6 targets via thm-six-target-bit-exact-parity.
--   2. thm-untrusted-compiler-sound: for ANY untrusted compiler comp : Src -> Bin,
--      an accepted certificate from checkIcf (or checkIcfDec) establishes
--      Path Val (evalIsa isa (comp s)) (sem s) without trusting comp.
--      Extended to cross-compiler / cross-target parity.
--   3. thm-ouroboros-icf-compounds: if an optimization pass opt preserves
--      IsCompiledFrom, iterating k Ouroboros stages preserves IsCompiledFrom
--      for all k : Nat. Extended to heterogeneous stage sequences, stage
--      addition, and cross-target Ouroboros parity.
--   4. thm-tampered-cert-knockout: counterfactual knockout (Path Bool true
--      false -> Empty) proving tampered certificates (z3_unsat = false or
--      smt2_bytes = 0) fail certMetaOk, are rejected by checkIcf, and cannot
--      forge acceptance. Includes executable sensitivity (valid != tampered)
--      and observable binary-tampering knockout.

-- ===
-- 0. Minimal Core Types & Helpers (Zero External Dependencies Beyond Prelude)
-- ===

compPath : {A : Type} {x y z : A} -> Path A x y -> Path A y z -> Path A x z
compPath {A} {x} p q = transport (\ i -> Path A x (q i)) p

data Empty : Type where

absurd : {A : Type} -> Empty -> A
absurd ()

data Unit : Type where
  tt : Unit

data Bool : Type where
  false : Bool
  true  : Bool

caseB : Bool -> Type
caseB true  = Unit
caseB false = Empty

true-neq-false : Path Bool true false -> Empty
true-neq-false p = subst caseB p tt

andB : Bool -> Bool -> Bool
andB false _ = false
andB true  b = b

andB-left-true : (a b : Bool) -> Path Bool (andB a b) true -> Path Bool a true
andB-left-true true  _ _ = refl
andB-left-true false _ p = absurd (true-neq-false (sym p))

andB-right-true : (a b : Bool) -> Path Bool (andB a b) true -> Path Bool b true
andB-right-true true  _ p = p
andB-right-true false _ p = absurd (true-neq-false (sym p))

data Nat : Type where
  zero : Nat
  suc  : Nat -> Nat

{-# BUILTIN NATURAL Nat #-}

Bot : Type
Bot = Empty

addN : Nat -> Nat -> Nat
addN zero    n = n
addN (suc m) n = suc (addN m n)

isNonZero : Nat -> Bool
isNonZero zero    = false
isNonZero (suc _) = true

isNonZero-suc : (n : Nat) -> Path Bool (isNonZero (suc n)) true
isNonZero-suc _ = refl

iter : {A : Type} -> (A -> A) -> Nat -> A -> A
iter _ zero    x = x
iter f (suc k) x = f (iter f k x)

iter-add :
  {A : Type} -> (f : A -> A) -> (m n : Nat) -> (x : A) ->
  Path A (iter f (addN m n) x) (iter f m (iter f n x))
iter-add _ zero    _ _ = refl
iter-add f (suc m) n x = cong f (iter-add f m n x)

data Sum (A B : Type) : Type where
  inl : A -> Sum A B
  inr : B -> Sum A B

data CertOutcome (A : Type) : Type where
  rejected : CertOutcome A
  accepted : A -> CertOutcome A

isAccepted : {A : Type} -> CertOutcome A -> Bool
isAccepted rejected     = false
isAccepted (accepted _) = true

accepted-neq-rejected :
  {A : Type} -> (x : A) -> Path (CertOutcome A) (accepted x) rejected -> Empty
accepted-neq-rejected _ p = true-neq-false (cong isAccepted p)

-- ===
-- 1. Target ISA Enumeration & IsCompiledFrom Relation
-- ===

data TargetIsa : Type where
  X86_64Avx2    : TargetIsa
  Aarch64Neon   : TargetIsa
  MachoArm64    : TargetIsa
  Wasm32Simd128 : TargetIsa
  SbpfV2        : TargetIsa
  BareMetalNone : TargetIsa

isBareMetalIsa : TargetIsa -> Bool
isBareMetalIsa X86_64Avx2    = false
isBareMetalIsa Aarch64Neon   = false
isBareMetalIsa MachoArm64    = false
isBareMetalIsa Wasm32Simd128 = false
isBareMetalIsa SbpfV2        = false
isBareMetalIsa BareMetalNone = true

-- Core refinement predicate: executing `bin` under `isa` produces `semVal`.
IsCompiledFrom :
  {Bin Val : Type} ->
  (isa : TargetIsa) ->
  (evalIsa : TargetIsa -> Bin -> Val) ->
  Bin -> Val -> Type
IsCompiledFrom {Val = Val} isa evalIsa bin semVal =
  Path Val (evalIsa isa bin) semVal

-- Transporting semantic equality into IsCompiledFrom.
icf-cong-sem :
  {Bin Val : Type} ->
  (isa : TargetIsa) ->
  (evalIsa : TargetIsa -> Bin -> Val) ->
  (bin : Bin) -> (v1 v2 : Val) ->
  IsCompiledFrom isa evalIsa bin v1 ->
  Path Val v1 v2 ->
  IsCompiledFrom isa evalIsa bin v2
icf-cong-sem _ _ _ _ _ p q = compPath p q

-- Semantic determinacy: a single compiled binary cannot refine two distinct values.
icf-unique-sem :
  {Bin Val : Type} ->
  (isa : TargetIsa) ->
  (evalIsa : TargetIsa -> Bin -> Val) ->
  (bin : Bin) -> (v1 v2 : Val) ->
  IsCompiledFrom isa evalIsa bin v1 ->
  IsCompiledFrom isa evalIsa bin v2 ->
  Path Val v1 v2
icf-unique-sem _ _ _ _ _ p1 p2 = compPath (sym p1) p2

-- ===
-- 2. Cross-Target Bit-Exact Parity (Transitivity Over All Six ISAs)
-- ===

thm-cross-target-bit-exact-parity :
  {Bin Val : Type} ->
  (t1 t2 : TargetIsa) ->
  (evalIsa : TargetIsa -> Bin -> Val) ->
  (b1 b2 : Bin) ->
  (sem : Val) ->
  IsCompiledFrom t1 evalIsa b1 sem ->
  IsCompiledFrom t2 evalIsa b2 sem ->
  Path Val (evalIsa t1 b1) (evalIsa t2 b2)
thm-cross-target-bit-exact-parity _ _ _ _ _ _ p1 p2 = compPath p1 (sym p2)

-- Parity is reflexive, symmetric, and transitive.
thm-parity-refl :
  {Bin Val : Type} ->
  (t : TargetIsa) -> (evalIsa : TargetIsa -> Bin -> Val) -> (b : Bin) ->
  Path Val (evalIsa t b) (evalIsa t b)
thm-parity-refl _ _ _ = refl

thm-parity-sym :
  {Bin Val : Type} ->
  (t1 t2 : TargetIsa) -> (evalIsa : TargetIsa -> Bin -> Val) ->
  (b1 b2 : Bin) ->
  Path Val (evalIsa t1 b1) (evalIsa t2 b2) ->
  Path Val (evalIsa t2 b2) (evalIsa t1 b1)
thm-parity-sym _ _ _ _ _ p = sym p

thm-parity-trans :
  {Bin Val : Type} ->
  (t1 t2 t3 : TargetIsa) -> (evalIsa : TargetIsa -> Bin -> Val) ->
  (b1 b2 b3 : Bin) ->
  Path Val (evalIsa t1 b1) (evalIsa t2 b2) ->
  Path Val (evalIsa t2 b2) (evalIsa t3 b3) ->
  Path Val (evalIsa t1 b1) (evalIsa t3 b3)
thm-parity-trans _ _ _ _ _ _ _ p12 p23 = compPath p12 p23

-- Bundle of compiled binaries across all 6 target ISAs sharing one semantics.
record SixTargetArtifacts
  {Bin Val : Type}
  (evalIsa : TargetIsa -> Bin -> Val)
  (sem : Val) : Type where
  constructor mkSixTargetArtifacts
  field
    bX86_64Avx2    : Bin
    bAarch64Neon   : Bin
    bMachoArm64    : Bin
    bWasm32Simd128 : Bin
    bSbpfV2        : Bin
    bBareMetalNone : Bin
    pX86_64Avx2    : IsCompiledFrom X86_64Avx2    evalIsa bX86_64Avx2    sem
    pAarch64Neon   : IsCompiledFrom Aarch64Neon   evalIsa bAarch64Neon   sem
    pMachoArm64    : IsCompiledFrom MachoArm64    evalIsa bMachoArm64    sem
    pWasm32Simd128 : IsCompiledFrom Wasm32Simd128 evalIsa bWasm32Simd128 sem
    pSbpfV2        : IsCompiledFrom SbpfV2        evalIsa bSbpfV2        sem
    pBareMetalNone : IsCompiledFrom BareMetalNone evalIsa bBareMetalNone sem

record SixTargetBitExactParity
  {Bin Val : Type}
  (evalIsa : TargetIsa -> Bin -> Val)
  (sem : Val)
  (a : SixTargetArtifacts evalIsa sem) : Type where
  constructor mkSixTargetBitExactParity
  field
    avx2-eq-neon :
      Path Val
        (evalIsa X86_64Avx2 (SixTargetArtifacts.bX86_64Avx2 a))
        (evalIsa Aarch64Neon (SixTargetArtifacts.bAarch64Neon a))
    neon-eq-macho :
      Path Val
        (evalIsa Aarch64Neon (SixTargetArtifacts.bAarch64Neon a))
        (evalIsa MachoArm64 (SixTargetArtifacts.bMachoArm64 a))
    macho-eq-wasm :
      Path Val
        (evalIsa MachoArm64 (SixTargetArtifacts.bMachoArm64 a))
        (evalIsa Wasm32Simd128 (SixTargetArtifacts.bWasm32Simd128 a))
    wasm-eq-sbpf :
      Path Val
        (evalIsa Wasm32Simd128 (SixTargetArtifacts.bWasm32Simd128 a))
        (evalIsa SbpfV2 (SixTargetArtifacts.bSbpfV2 a))
    sbpf-eq-bare :
      Path Val
        (evalIsa SbpfV2 (SixTargetArtifacts.bSbpfV2 a))
        (evalIsa BareMetalNone (SixTargetArtifacts.bBareMetalNone a))
    avx2-eq-bare :
      Path Val
        (evalIsa X86_64Avx2 (SixTargetArtifacts.bX86_64Avx2 a))
        (evalIsa BareMetalNone (SixTargetArtifacts.bBareMetalNone a))

thm-six-target-bit-exact-parity :
  {Bin Val : Type} ->
  (evalIsa : TargetIsa -> Bin -> Val) ->
  (sem : Val) ->
  (a : SixTargetArtifacts evalIsa sem) ->
  SixTargetBitExactParity evalIsa sem a
thm-six-target-bit-exact-parity evalIsa sem a =
  let c12 = thm-cross-target-bit-exact-parity
              X86_64Avx2 Aarch64Neon evalIsa
              (SixTargetArtifacts.bX86_64Avx2 a)
              (SixTargetArtifacts.bAarch64Neon a) sem
              (SixTargetArtifacts.pX86_64Avx2 a)
              (SixTargetArtifacts.pAarch64Neon a)
      c23 = thm-cross-target-bit-exact-parity
              Aarch64Neon MachoArm64 evalIsa
              (SixTargetArtifacts.bAarch64Neon a)
              (SixTargetArtifacts.bMachoArm64 a) sem
              (SixTargetArtifacts.pAarch64Neon a)
              (SixTargetArtifacts.pMachoArm64 a)
      c34 = thm-cross-target-bit-exact-parity
              MachoArm64 Wasm32Simd128 evalIsa
              (SixTargetArtifacts.bMachoArm64 a)
              (SixTargetArtifacts.bWasm32Simd128 a) sem
              (SixTargetArtifacts.pMachoArm64 a)
              (SixTargetArtifacts.pWasm32Simd128 a)
      c45 = thm-cross-target-bit-exact-parity
              Wasm32Simd128 SbpfV2 evalIsa
              (SixTargetArtifacts.bWasm32Simd128 a)
              (SixTargetArtifacts.bSbpfV2 a) sem
              (SixTargetArtifacts.pWasm32Simd128 a)
              (SixTargetArtifacts.pSbpfV2 a)
      c56 = thm-cross-target-bit-exact-parity
              SbpfV2 BareMetalNone evalIsa
              (SixTargetArtifacts.bSbpfV2 a)
              (SixTargetArtifacts.bBareMetalNone a) sem
              (SixTargetArtifacts.pSbpfV2 a)
              (SixTargetArtifacts.pBareMetalNone a)
      c16 = compPath c12 (compPath c23 (compPath c34 (compPath c45 c56)))
  in mkSixTargetBitExactParity c12 c23 c34 c45 c56 c16

-- Generic lookup into SixTargetArtifacts so ANY pair (t1, t2) achieves parity.
artifactBin :
  {Bin Val : Type} -> {evalIsa : TargetIsa -> Bin -> Val} -> {sem : Val} ->
  SixTargetArtifacts evalIsa sem -> TargetIsa -> Bin
artifactBin a X86_64Avx2    = SixTargetArtifacts.bX86_64Avx2 a
artifactBin a Aarch64Neon   = SixTargetArtifacts.bAarch64Neon a
artifactBin a MachoArm64    = SixTargetArtifacts.bMachoArm64 a
artifactBin a Wasm32Simd128 = SixTargetArtifacts.bWasm32Simd128 a
artifactBin a SbpfV2        = SixTargetArtifacts.bSbpfV2 a
artifactBin a BareMetalNone = SixTargetArtifacts.bBareMetalNone a

artifactIcf :
  {Bin Val : Type} -> {evalIsa : TargetIsa -> Bin -> Val} -> {sem : Val} ->
  (a : SixTargetArtifacts evalIsa sem) -> (t : TargetIsa) ->
  IsCompiledFrom t evalIsa (artifactBin a t) sem
artifactIcf a X86_64Avx2    = SixTargetArtifacts.pX86_64Avx2 a
artifactIcf a Aarch64Neon   = SixTargetArtifacts.pAarch64Neon a
artifactIcf a MachoArm64    = SixTargetArtifacts.pMachoArm64 a
artifactIcf a Wasm32Simd128 = SixTargetArtifacts.pWasm32Simd128 a
artifactIcf a SbpfV2        = SixTargetArtifacts.pSbpfV2 a
artifactIcf a BareMetalNone = SixTargetArtifacts.pBareMetalNone a

thm-all-pairs-target-parity :
  {Bin Val : Type} ->
  (evalIsa : TargetIsa -> Bin -> Val) ->
  (sem : Val) ->
  (a : SixTargetArtifacts evalIsa sem) ->
  (t1 t2 : TargetIsa) ->
  Path Val (evalIsa t1 (artifactBin a t1)) (evalIsa t2 (artifactBin a t2))
thm-all-pairs-target-parity evalIsa sem a t1 t2 =
  thm-cross-target-bit-exact-parity t1 t2 evalIsa
    (artifactBin a t1) (artifactBin a t2) sem
    (artifactIcf a t1) (artifactIcf a t2)

-- ===
-- 3. Proof-Carrying Certificate Checker & Untrusted Compiler Soundness
-- ===

record CertMeta : Type where
  constructor mkCertMeta
  field
    z3Unsat   : Bool
    smt2Bytes : Nat

certMetaOk : CertMeta -> Bool
certMetaOk m = andB (CertMeta.z3Unsat m) (isNonZero (CertMeta.smt2Bytes m))

certMetaOk-z3Unsat :
  (m : CertMeta) -> Path Bool (certMetaOk m) true ->
  Path Bool (CertMeta.z3Unsat m) true
certMetaOk-z3Unsat m p =
  andB-left-true (CertMeta.z3Unsat m) (isNonZero (CertMeta.smt2Bytes m)) p

certMetaOk-smt2NonZero :
  (m : CertMeta) -> Path Bool (certMetaOk m) true ->
  Path Bool (isNonZero (CertMeta.smt2Bytes m)) true
certMetaOk-smt2NonZero m p =
  andB-right-true (CertMeta.z3Unsat m) (isNonZero (CertMeta.smt2Bytes m)) p

record IcfCert
  {Bin Val : Type}
  (isa : TargetIsa)
  (evalIsa : TargetIsa -> Bin -> Val)
  (bin : Bin)
  (semVal : Val) : Type where
  constructor mkIcfCert
  field
    meta    : CertMeta
    metaOk  : Path Bool (certMetaOk meta) true
    refines : IsCompiledFrom isa evalIsa bin semVal

-- Fail-closed certificate check: rejects unless both certMetaOk is true
-- AND the proof-producing verifier returns accepted.
checkIcfAux :
  {Bin Val : Type} ->
  (isa : TargetIsa) ->
  (evalIsa : TargetIsa -> Bin -> Val) ->
  (bin : Bin) ->
  (semVal : Val) ->
  (meta : CertMeta) ->
  (b : Bool) ->
  Path Bool (certMetaOk meta) b ->
  CertOutcome (IsCompiledFrom isa evalIsa bin semVal) ->
  CertOutcome (IcfCert isa evalIsa bin semVal)
checkIcfAux _ _ _ _ _ false _ _ = rejected
checkIcfAux _ _ _ _ _ true  _ rejected = rejected
checkIcfAux _ _ _ _ meta true ok (accepted pf) =
  accepted (mkIcfCert meta ok pf)

checkIcf :
  {Bin Val : Type} ->
  (isa : TargetIsa) ->
  (evalIsa : TargetIsa -> Bin -> Val) ->
  (bin : Bin) ->
  (semVal : Val) ->
  (meta : CertMeta) ->
  CertOutcome (IsCompiledFrom isa evalIsa bin semVal) ->
  CertOutcome (IcfCert isa evalIsa bin semVal)
checkIcf isa evalIsa bin semVal meta verify =
  checkIcfAux isa evalIsa bin semVal meta (certMetaOk meta) refl verify

-- Concrete decidable checker for any Val equipped with a sound boolean equality.
decVerifyAux :
  {Bin Val : Type} ->
  (isa : TargetIsa) ->
  (evalIsa : TargetIsa -> Bin -> Val) ->
  (eqVal : Val -> Val -> Bool) ->
  (eqSound : (x y : Val) -> Path Bool (eqVal x y) true -> Path Val x y) ->
  (bin : Bin) ->
  (semVal : Val) ->
  (b : Bool) ->
  Path Bool (eqVal (evalIsa isa bin) semVal) b ->
  CertOutcome (IsCompiledFrom isa evalIsa bin semVal)
decVerifyAux _ _ _ _ _ _ false _ = rejected
decVerifyAux isa evalIsa _ eqSound bin semVal true ok =
  accepted (eqSound (evalIsa isa bin) semVal ok)

checkIcfDec :
  {Bin Val : Type} ->
  (isa : TargetIsa) ->
  (evalIsa : TargetIsa -> Bin -> Val) ->
  (eqVal : Val -> Val -> Bool) ->
  (eqSound : (x y : Val) -> Path Bool (eqVal x y) true -> Path Val x y) ->
  (bin : Bin) ->
  (semVal : Val) ->
  (meta : CertMeta) ->
  CertOutcome (IcfCert isa evalIsa bin semVal)
checkIcfDec isa evalIsa eqVal eqSound bin semVal meta =
  checkIcf isa evalIsa bin semVal meta
    (decVerifyAux isa evalIsa eqVal eqSound bin semVal
      (eqVal (evalIsa isa bin) semVal) refl)

-- Helper extracting an IcfCert from an accepted CertOutcome.
extractAccepted :
  {A : Type} -> (out : CertOutcome A) ->
  Path Bool (isAccepted out) true -> A
extractAccepted rejected     p = absurd (true-neq-false (sym p))
extractAccepted (accepted x) _ = x

-- Theorem: for ANY untrusted compiler comp : Src -> Bin, if checkIcf on
-- (comp s) and (sem s) accepts, then Path Val (eval isa (comp s)) (sem s)
-- holds without trusting comp.
thm-untrusted-compiler-sound :
  {Src Bin Val : Type} ->
  (isa : TargetIsa) ->
  (evalIsa : TargetIsa -> Bin -> Val) ->
  (comp : Src -> Bin) ->
  (sem : Src -> Val) ->
  (s : Src) ->
  (meta : CertMeta) ->
  (verify : CertOutcome (IsCompiledFrom isa evalIsa (comp s) (sem s))) ->
  Path Bool (isAccepted (checkIcf isa evalIsa (comp s) (sem s) meta verify)) true ->
  Path Val (evalIsa isa (comp s)) (sem s)
thm-untrusted-compiler-sound isa evalIsa comp sem s meta verify ok =
  IcfCert.refines (extractAccepted (checkIcf isa evalIsa (comp s) (sem s) meta verify) ok)

-- Companion form when the caller explicitly witnesses `checkIcf ... == accepted cert`.
thm-untrusted-compiler-cert-sound :
  {Src Bin Val : Type} ->
  (isa : TargetIsa) ->
  (evalIsa : TargetIsa -> Bin -> Val) ->
  (comp : Src -> Bin) ->
  (sem : Src -> Val) ->
  (s : Src) ->
  (meta : CertMeta) ->
  (verify : CertOutcome (IsCompiledFrom isa evalIsa (comp s) (sem s))) ->
  (cert : IcfCert isa evalIsa (comp s) (sem s)) ->
  Path (CertOutcome (IcfCert isa evalIsa (comp s) (sem s)))
    (checkIcf isa evalIsa (comp s) (sem s) meta verify)
    (accepted cert) ->
  Path Val (evalIsa isa (comp s)) (sem s)
thm-untrusted-compiler-cert-sound _ _ _ _ _ _ _ cert _ = IcfCert.refines cert

-- Direct decidable corollary requiring zero proof oracle from the caller.
thm-untrusted-compiler-dec-sound :
  {Src Bin Val : Type} ->
  (isa : TargetIsa) ->
  (evalIsa : TargetIsa -> Bin -> Val) ->
  (eqVal : Val -> Val -> Bool) ->
  (eqSound : (x y : Val) -> Path Bool (eqVal x y) true -> Path Val x y) ->
  (comp : Src -> Bin) ->
  (sem : Src -> Val) ->
  (s : Src) ->
  (meta : CertMeta) ->
  Path Bool
    (isAccepted (checkIcfDec isa evalIsa eqVal eqSound (comp s) (sem s) meta))
    true ->
  Path Val (evalIsa isa (comp s)) (sem s)
thm-untrusted-compiler-dec-sound isa evalIsa eqVal eqSound comp sem s meta ok =
  IcfCert.refines
    (extractAccepted (checkIcfDec isa evalIsa eqVal eqSound (comp s) (sem s) meta) ok)

-- An accepted certificate also enforces non-vacuous solver metadata.
thm-cert-enforces-z3-and-smt2 :
  {Bin Val : Type} ->
  (isa : TargetIsa) ->
  (evalIsa : TargetIsa -> Bin -> Val) ->
  (bin : Bin) ->
  (semVal : Val) ->
  (cert : IcfCert isa evalIsa bin semVal) ->
  Sum (Path Bool (CertMeta.z3Unsat (IcfCert.meta cert)) true) Empty
thm-cert-enforces-z3-and-smt2 _ _ _ _ cert =
  inl (certMetaOk-z3Unsat (IcfCert.meta cert) (IcfCert.metaOk cert))

thm-cert-enforces-smt2-nonzero :
  {Bin Val : Type} ->
  (isa : TargetIsa) ->
  (evalIsa : TargetIsa -> Bin -> Val) ->
  (bin : Bin) ->
  (semVal : Val) ->
  (cert : IcfCert isa evalIsa bin semVal) ->
  Path Bool (isNonZero (CertMeta.smt2Bytes (IcfCert.meta cert))) true
thm-cert-enforces-smt2-nonzero _ _ _ _ cert =
  certMetaOk-smt2NonZero (IcfCert.meta cert) (IcfCert.metaOk cert)

-- Two completely untrusted compilers targeting distinct ISAs agree bit-for-bit
-- whenever each output carries an accepted certificate for sem s.
thm-two-untrusted-compilers-parity :
  {Src Bin Val : Type} ->
  (t1 t2 : TargetIsa) ->
  (evalIsa : TargetIsa -> Bin -> Val) ->
  (comp1 comp2 : Src -> Bin) ->
  (sem : Src -> Val) ->
  (s : Src) ->
  (c1 : IcfCert t1 evalIsa (comp1 s) (sem s)) ->
  (c2 : IcfCert t2 evalIsa (comp2 s) (sem s)) ->
  Path Val (evalIsa t1 (comp1 s)) (evalIsa t2 (comp2 s))
thm-two-untrusted-compilers-parity t1 t2 evalIsa comp1 comp2 sem s c1 c2 =
  thm-cross-target-bit-exact-parity t1 t2 evalIsa (comp1 s) (comp2 s) (sem s)
    (IcfCert.refines c1) (IcfCert.refines c2)

-- ===
-- 4. Ouroboros Fixed-Point Compounding Over k Stages
-- ===

PreservesIcf :
  {Bin Val : Type} ->
  (isa : TargetIsa) ->
  (evalIsa : TargetIsa -> Bin -> Val) ->
  (opt : Bin -> Bin) ->
  Type
PreservesIcf {Bin} {Val} isa evalIsa opt =
  (b : Bin) -> (v : Val) ->
  IsCompiledFrom isa evalIsa b v ->
  IsCompiledFrom isa evalIsa (opt b) v

-- Main theorem: iterating k Ouroboros stages preserves IsCompiledFrom for all k.
thm-ouroboros-icf-compounds :
  {Bin Val : Type} ->
  (isa : TargetIsa) ->
  (evalIsa : TargetIsa -> Bin -> Val) ->
  (opt : Bin -> Bin) ->
  (pres : PreservesIcf isa evalIsa opt) ->
  (k : Nat) ->
  (b : Bin) ->
  (v : Val) ->
  IsCompiledFrom isa evalIsa b v ->
  IsCompiledFrom isa evalIsa (iter opt k b) v
thm-ouroboros-icf-compounds _ _ _ _ zero _ _ icf = icf
thm-ouroboros-icf-compounds isa evalIsa opt pres (suc k) b v icf =
  pres (iter opt k b) v (thm-ouroboros-icf-compounds isa evalIsa opt pres k b v icf)

-- Heterogeneous pipeline: stage i may apply a distinct verified pass (pass i).
iterSeq : {A : Type} -> (Nat -> A -> A) -> Nat -> A -> A
iterSeq _    zero    x = x
iterSeq pass (suc k) x = pass k (iterSeq pass k x)

thm-ouroboros-heterogeneous-compounds :
  {Bin Val : Type} ->
  (isa : TargetIsa) ->
  (evalIsa : TargetIsa -> Bin -> Val) ->
  (pass : Nat -> Bin -> Bin) ->
  (pres : (stage : Nat) -> PreservesIcf isa evalIsa (pass stage)) ->
  (k : Nat) ->
  (b : Bin) ->
  (v : Val) ->
  IsCompiledFrom isa evalIsa b v ->
  IsCompiledFrom isa evalIsa (iterSeq pass k b) v
thm-ouroboros-heterogeneous-compounds _ _ _ _ zero _ _ icf = icf
thm-ouroboros-heterogeneous-compounds isa evalIsa pass pres (suc k) b v icf =
  pres k (iterSeq pass k b) v
    (thm-ouroboros-heterogeneous-compounds isa evalIsa pass pres k b v icf)

-- Composing m stages after n stages preserves IsCompiledFrom directly.
thm-ouroboros-stage-add-sound :
  {Bin Val : Type} ->
  (isa : TargetIsa) ->
  (evalIsa : TargetIsa -> Bin -> Val) ->
  (opt : Bin -> Bin) ->
  (pres : PreservesIcf isa evalIsa opt) ->
  (m n : Nat) ->
  (b : Bin) ->
  (v : Val) ->
  IsCompiledFrom isa evalIsa b v ->
  Path Val (evalIsa isa (iter opt (addN m n) b)) (evalIsa isa (iter opt m (iter opt n b)))
thm-ouroboros-stage-add-sound isa evalIsa opt _ m n b _ _ =
  cong (evalIsa isa) (iter-add opt m n b)

-- Cross-target parity survives arbitrary Ouroboros iteration depths k1, k2.
thm-ouroboros-cross-target-parity :
  {Bin Val : Type} ->
  (t1 t2 : TargetIsa) ->
  (evalIsa : TargetIsa -> Bin -> Val) ->
  (opt1 opt2 : Bin -> Bin) ->
  (pres1 : PreservesIcf t1 evalIsa opt1) ->
  (pres2 : PreservesIcf t2 evalIsa opt2) ->
  (k1 k2 : Nat) ->
  (b1 b2 : Bin) ->
  (sem : Val) ->
  IsCompiledFrom t1 evalIsa b1 sem ->
  IsCompiledFrom t2 evalIsa b2 sem ->
  Path Val (evalIsa t1 (iter opt1 k1 b1)) (evalIsa t2 (iter opt2 k2 b2))
thm-ouroboros-cross-target-parity t1 t2 evalIsa opt1 opt2 pres1 pres2 k1 k2 b1 b2 sem p1 p2 =
  thm-cross-target-bit-exact-parity t1 t2 evalIsa
    (iter opt1 k1 b1) (iter opt2 k2 b2) sem
    (thm-ouroboros-icf-compounds t1 evalIsa opt1 pres1 k1 b1 sem p1)
    (thm-ouroboros-icf-compounds t2 evalIsa opt2 pres2 k2 b2 sem p2)

-- Stage-level certificate preservation: an accepted certificate can be lifted
-- through k Ouroboros optimization stages without losing metadata validity.
liftCertIter :
  {Bin Val : Type} ->
  (isa : TargetIsa) ->
  (evalIsa : TargetIsa -> Bin -> Val) ->
  (opt : Bin -> Bin) ->
  (pres : PreservesIcf isa evalIsa opt) ->
  (k : Nat) ->
  (b : Bin) ->
  (sem : Val) ->
  IcfCert isa evalIsa b sem ->
  IcfCert isa evalIsa (iter opt k b) sem
liftCertIter isa evalIsa opt pres k b sem cert =
  mkIcfCert
    (IcfCert.meta cert)
    (IcfCert.metaOk cert)
    (thm-ouroboros-icf-compounds isa evalIsa opt pres k b sem (IcfCert.refines cert))

-- ===
-- 5. Counterfactual Knockout: Tampered Certificates & Tampered Binaries
-- ===

-- Tampering predicate: either z3_unsat = false or smt2_bytes = 0.
isTampered : CertMeta -> Type
isTampered m =
  Sum (Path Bool (CertMeta.z3Unsat m) false)
      (Path Bool (isNonZero (CertMeta.smt2Bytes m)) false)

-- Helper: certMetaOk returns false whenever either field is tampered.
tampered-meta-is-false :
  (m : CertMeta) -> isTampered m -> Path Bool (certMetaOk m) false
tampered-meta-is-false m (inl zf) =
  cong (\ b -> andB b (isNonZero (CertMeta.smt2Bytes m))) zf
tampered-meta-is-false m (inr sz) =
  compPath
    (cong (andB (CertMeta.z3Unsat m)) sz)
    (andB-false-r (CertMeta.z3Unsat m))
  where
    andB-false-r : (b : Bool) -> Path Bool (andB b false) false
    andB-false-r false = refl
    andB-false-r true  = refl

-- Direct knockouts for the two concrete tampering modes.
thm-tampered-z3-unsat-false :
  (n : Nat) -> Path Bool (certMetaOk (mkCertMeta false n)) true -> Empty
thm-tampered-z3-unsat-false _ p = true-neq-false (sym p)

thm-tampered-smt2-bytes-zero :
  (u : Bool) -> Path Bool (certMetaOk (mkCertMeta u zero)) true -> Empty
thm-tampered-smt2-bytes-zero false p = true-neq-false (sym p)
thm-tampered-smt2-bytes-zero true  p = true-neq-false (sym p)

-- checkIcfAux returns rejected whenever its metadata check boolean is false.
checkIcfAux-false-rejected :
  {Bin Val : Type} ->
  (isa : TargetIsa) ->
  (evalIsa : TargetIsa -> Bin -> Val) ->
  (bin : Bin) ->
  (semVal : Val) ->
  (meta : CertMeta) ->
  (b : Bool) ->
  (pb : Path Bool (certMetaOk meta) b) ->
  (bf : Path Bool b false) ->
  (verify : CertOutcome (IsCompiledFrom isa evalIsa bin semVal)) ->
  Path (CertOutcome (IcfCert isa evalIsa bin semVal))
    (checkIcfAux isa evalIsa bin semVal meta b pb verify)
    rejected
checkIcfAux-false-rejected _ _ _ _ _ false _ _ _ = refl
checkIcfAux-false-rejected _ _ _ _ _ true  _ bf _ = absurd (true-neq-false bf)

-- Any tampered certificate causes checkIcf to return rejected unconditionally.
thm-tampered-check-rejected :
  {Bin Val : Type} ->
  (isa : TargetIsa) ->
  (evalIsa : TargetIsa -> Bin -> Val) ->
  (bin : Bin) ->
  (semVal : Val) ->
  (meta : CertMeta) ->
  (tamp : isTampered meta) ->
  (verify : CertOutcome (IsCompiledFrom isa evalIsa bin semVal)) ->
  Path (CertOutcome (IcfCert isa evalIsa bin semVal))
    (checkIcf isa evalIsa bin semVal meta verify)
    rejected
thm-tampered-check-rejected isa evalIsa bin semVal meta tamp verify =
  checkIcfAux-false-rejected isa evalIsa bin semVal meta
    (certMetaOk meta) refl (tampered-meta-is-false meta tamp) verify

-- Counterfactual knockout: a tampered certificate CANNOT be accepted,
-- reducing any hypothetical acceptance to Path Bool true false -> Empty.
thm-tampered-cert-knockout :
  {Bin Val : Type} ->
  (isa : TargetIsa) ->
  (evalIsa : TargetIsa -> Bin -> Val) ->
  (bin : Bin) ->
  (semVal : Val) ->
  (meta : CertMeta) ->
  (tamp : isTampered meta) ->
  (verify : CertOutcome (IsCompiledFrom isa evalIsa bin semVal)) ->
  (cert : IcfCert isa evalIsa bin semVal) ->
  Path (CertOutcome (IcfCert isa evalIsa bin semVal))
    (checkIcf isa evalIsa bin semVal meta verify)
    (accepted cert) ->
  Empty
thm-tampered-cert-knockout isa evalIsa bin semVal meta tamp verify cert acc =
  let rej = thm-tampered-check-rejected isa evalIsa bin semVal meta tamp verify
  in accepted-neq-rejected cert (compPath (sym acc) rej)

-- Executable non-degeneracy / sensitivity check: valid metadata accepts while
-- either tampered variant rejects (certMetaOk valid != certMetaOk tampered).
thm-valid-meta-ok :
  (n : Nat) -> Path Bool (certMetaOk (mkCertMeta true (suc n))) true
thm-valid-meta-ok _ = refl

thm-knockout-valid-vs-z3-tampered :
  (n : Nat) ->
  Path Bool
    (certMetaOk (mkCertMeta true (suc n)))
    (certMetaOk (mkCertMeta false (suc n))) ->
  Empty
thm-knockout-valid-vs-z3-tampered _ p = true-neq-false p

thm-knockout-valid-vs-smt2-zero :
  (n : Nat) ->
  Path Bool
    (certMetaOk (mkCertMeta true (suc n)))
    (certMetaOk (mkCertMeta true zero)) ->
  Empty
thm-knockout-valid-vs-smt2-zero _ p = true-neq-false p

-- Sensitivity at the checker level: flipping z3Unsat or zeroing smt2Bytes
-- flips checkIcf output from accepted (true) to rejected (false).
thm-knockout-checker-z3-sensitivity :
  {Bin Val : Type} ->
  (isa : TargetIsa) ->
  (evalIsa : TargetIsa -> Bin -> Val) ->
  (bin : Bin) ->
  (semVal : Val) ->
  (n : Nat) ->
  (pf : IsCompiledFrom isa evalIsa bin semVal) ->
  Path Bool
    (isAccepted (checkIcf isa evalIsa bin semVal (mkCertMeta true (suc n)) (accepted pf)))
    (isAccepted (checkIcf isa evalIsa bin semVal (mkCertMeta false (suc n)) (accepted pf))) ->
  Empty
thm-knockout-checker-z3-sensitivity _ _ _ _ _ _ p = true-neq-false p

thm-knockout-checker-smt2-sensitivity :
  {Bin Val : Type} ->
  (isa : TargetIsa) ->
  (evalIsa : TargetIsa -> Bin -> Val) ->
  (bin : Bin) ->
  (semVal : Val) ->
  (n : Nat) ->
  (pf : IsCompiledFrom isa evalIsa bin semVal) ->
  Path Bool
    (isAccepted (checkIcf isa evalIsa bin semVal (mkCertMeta true (suc n)) (accepted pf)))
    (isAccepted (checkIcf isa evalIsa bin semVal (mkCertMeta true zero) (accepted pf))) ->
  Empty
thm-knockout-checker-smt2-sensitivity _ _ _ _ _ _ p = true-neq-false p

-- Observable binary-tampering knockout: if a tampered binary differs from a
-- sound binary on any boolean observation, it cannot refine the same semantics.
thm-knockout-tampered-binary :
  {Bin Val : Type} ->
  (isa : TargetIsa) ->
  (evalIsa : TargetIsa -> Bin -> Val) ->
  (obs : Val -> Bool) ->
  (bValid bTampered : Bin) ->
  (semVal : Val) ->
  IsCompiledFrom isa evalIsa bValid semVal ->
  Path Bool (obs (evalIsa isa bValid)) true ->
  Path Bool (obs (evalIsa isa bTampered)) false ->
  IsCompiledFrom isa evalIsa bTampered semVal ->
  Empty
thm-knockout-tampered-binary {Val = Val} isa evalIsa obs bValid bTampered semVal pValid oValid oTamp pTamp =
  let eqVal : Path Val (evalIsa isa bValid) (evalIsa isa bTampered)
      eqVal = compPath pValid (sym pTamp)
      eqBool : Path Bool true false
      eqBool = compPath (sym oValid) (compPath (cong obs eqVal) oTamp)
  in true-neq-false eqBool

-- ===
-- 6. Concrete Multi-Target Instantiation & ZICF0001 Wire-Layout Bounds
-- ===

-- Concrete arithmetic & decidable equality on Nat (used by concrete evaluators
-- and by the concrete checkIcfDec instantiation below).
addN-zero-r : (m : Nat) -> Path Nat (addN m 0) m
addN-zero-r zero    = refl
addN-zero-r (suc m) = cong suc (addN-zero-r m)

addN-suc-r : (m n : Nat) -> Path Nat (addN m (suc n)) (suc (addN m n))
addN-suc-r zero    _ = refl
addN-suc-r (suc m) n = cong suc (addN-suc-r m n)

addN-comm : (m n : Nat) -> Path Nat (addN m n) (addN n m)
addN-comm zero    n = sym (addN-zero-r n)
addN-comm (suc m) n = compPath (cong suc (addN-comm m n)) (sym (addN-suc-r n m))

addN-assoc : (a b c : Nat) -> Path Nat (addN (addN a b) c) (addN a (addN b c))
addN-assoc zero    _ _ = refl
addN-assoc (suc a) b c = cong suc (addN-assoc a b c)

addN-swap : (a b c : Nat) -> Path Nat (addN a (addN b c)) (addN b (addN a c))
addN-swap a b c =
  compPath (sym (addN-assoc a b c))
    (compPath (cong (\ x -> addN x c) (addN-comm a b))
              (addN-assoc b a c))

mulN : Nat -> Nat -> Nat
mulN zero    _ = 0
mulN (suc m) n = addN n (mulN m n)

mulN-zero-r : (m : Nat) -> Path Nat (mulN m 0) 0
mulN-zero-r zero    = refl
mulN-zero-r (suc m) = mulN-zero-r m

mulN-suc-r : (m n : Nat) -> Path Nat (mulN m (suc n)) (addN m (mulN m n))
mulN-suc-r zero    _ = refl
mulN-suc-r (suc m) n =
  cong suc (compPath (cong (addN n) (mulN-suc-r m n))
                     (addN-swap n m (mulN m n)))

mulN-comm : (m n : Nat) -> Path Nat (mulN m n) (mulN n m)
mulN-comm zero    n = sym (mulN-zero-r n)
mulN-comm (suc m) n = compPath (cong (addN n) (mulN-comm m n)) (sym (mulN-suc-r n m))

mulAcc : Nat -> Nat -> Nat -> Nat
mulAcc zero    _ acc = acc
mulAcc (suc m) n acc = mulAcc m n (addN n acc)

mulAcc-eq : (m n acc : Nat) -> Path Nat (mulAcc m n acc) (addN (mulN m n) acc)
mulAcc-eq zero    _ _   = refl
mulAcc-eq (suc m) n acc =
  compPath (mulAcc-eq m n (addN n acc))
    (compPath (addN-swap (mulN m n) n acc)
              (sym (addN-assoc n (mulN m n) acc)))

subN : Nat -> Nat -> Nat
subN zero    _       = 0
subN (suc m) zero    = suc m
subN (suc m) (suc n) = subN m n

natEq : Nat -> Nat -> Bool
natEq zero    zero    = true
natEq zero    (suc _) = false
natEq (suc _) zero    = false
natEq (suc m) (suc n) = natEq m n

natEq-sound : (m n : Nat) -> Path Bool (natEq m n) true -> Path Nat m n
natEq-sound zero    zero    _ = refl
natEq-sound zero    (suc _) p = absurd (true-neq-false (sym p))
natEq-sound (suc _) zero    p = absurd (true-neq-false (sym p))
natEq-sound (suc m) (suc n) p = cong suc (natEq-sound m n p)

-- Concrete ZICF0001 wire-layout bounds (114-byte header + 32-byte digest = 146 bytes).
ZICF_HEADER_LEN : Nat
ZICF_HEADER_LEN = 114

ZICF_CERT_LEN : Nat
ZICF_CERT_LEN = 146

thm-zicf-wire-layout-exact : Path Nat (addN ZICF_HEADER_LEN 32) ZICF_CERT_LEN
thm-zicf-wire-layout-exact = refl

thm-zicf-cert-nonzero : Path Bool (isNonZero ZICF_CERT_LEN) true
thm-zicf-cert-nonzero = refl

zicfCertMeta : CertMeta
zicfCertMeta = mkCertMeta true ZICF_CERT_LEN

thm-zicf-meta-ok : Path Bool (certMetaOk zicfCertMeta) true
thm-zicf-meta-ok = refl

-- Concrete mini-ISA AST & distinct per-target evaluators over Nat pairs (x0, x1).
data ConcreteOp : Type where
  OpAdd   : ConcreteOp
  OpSub   : ConcreteOp
  OpMul   : ConcreteOp
  OpConst : Nat -> ConcreteOp

record PairNat : Type where
  constructor mkPair
  field
    fst : Nat
    snd : Nat

evalOpSem : ConcreteOp -> PairNat -> Nat
evalOpSem OpAdd       (mkPair x0 x1) = addN x0 x1
evalOpSem OpSub       (mkPair x0 x1) = subN x0 x1
evalOpSem OpMul       (mkPair x0 x1) = mulN x0 x1
evalOpSem (OpConst c) _              = c

-- Each ISA lowers arithmetic via a distinct schedule:
--   X86_64Avx2 / SbpfV2           : direct operand order
--   Aarch64Neon / MachoArm64      : commuted Add/Mul operand order
--   Wasm32Simd128 / BareMetalNone : stack-accumulator lowering
evalConcrete : TargetIsa -> ConcreteOp -> PairNat -> Nat
evalConcrete X86_64Avx2    OpAdd       (mkPair x0 x1) = addN x0 x1
evalConcrete X86_64Avx2    OpSub       (mkPair x0 x1) = subN x0 x1
evalConcrete X86_64Avx2    OpMul       (mkPair x0 x1) = mulN x0 x1
evalConcrete X86_64Avx2    (OpConst c) _              = c
evalConcrete Aarch64Neon   OpAdd       (mkPair x0 x1) = addN x1 x0
evalConcrete Aarch64Neon   OpSub       (mkPair x0 x1) = subN x0 x1
evalConcrete Aarch64Neon   OpMul       (mkPair x0 x1) = mulN x1 x0
evalConcrete Aarch64Neon   (OpConst c) _              = c
evalConcrete MachoArm64    OpAdd       (mkPair x0 x1) = addN x1 x0
evalConcrete MachoArm64    OpSub       (mkPair x0 x1) = subN x0 x1
evalConcrete MachoArm64    OpMul       (mkPair x0 x1) = mulN x1 x0
evalConcrete MachoArm64    (OpConst c) _              = c
evalConcrete Wasm32Simd128 OpAdd       (mkPair x0 x1) = addN x0 (addN x1 0)
evalConcrete Wasm32Simd128 OpSub       (mkPair x0 x1) = subN x0 x1
evalConcrete Wasm32Simd128 OpMul       (mkPair x0 x1) = mulAcc x0 x1 0
evalConcrete Wasm32Simd128 (OpConst c) _              = addN c 0
evalConcrete SbpfV2        OpAdd       (mkPair x0 x1) = addN x0 x1
evalConcrete SbpfV2        OpSub       (mkPair x0 x1) = subN x0 x1
evalConcrete SbpfV2        OpMul       (mkPair x0 x1) = mulN x0 x1
evalConcrete SbpfV2        (OpConst c) _              = c
evalConcrete BareMetalNone OpAdd       (mkPair x0 x1) = addN x0 (addN x1 0)
evalConcrete BareMetalNone OpSub       (mkPair x0 x1) = subN x0 x1
evalConcrete BareMetalNone OpMul       (mkPair x0 x1) = mulAcc x0 x1 0
evalConcrete BareMetalNone (OpConst c) _              = addN c 0

evalOpIsaAt : PairNat -> TargetIsa -> ConcreteOp -> Nat
evalOpIsaAt p isa op = evalConcrete isa op p

concreteOp-icf :
  (t : TargetIsa) -> (op : ConcreteOp) -> (p : PairNat) ->
  IsCompiledFrom t (evalOpIsaAt p) op (evalOpSem op p)
concreteOp-icf X86_64Avx2    OpAdd       _              = refl
concreteOp-icf X86_64Avx2    OpSub       _              = refl
concreteOp-icf X86_64Avx2    OpMul       _              = refl
concreteOp-icf X86_64Avx2    (OpConst _) _              = refl
concreteOp-icf Aarch64Neon   OpAdd       (mkPair x0 x1) = addN-comm x1 x0
concreteOp-icf Aarch64Neon   OpSub       _              = refl
concreteOp-icf Aarch64Neon   OpMul       (mkPair x0 x1) = mulN-comm x1 x0
concreteOp-icf Aarch64Neon   (OpConst _) _              = refl
concreteOp-icf MachoArm64    OpAdd       (mkPair x0 x1) = addN-comm x1 x0
concreteOp-icf MachoArm64    OpSub       _              = refl
concreteOp-icf MachoArm64    OpMul       (mkPair x0 x1) = mulN-comm x1 x0
concreteOp-icf MachoArm64    (OpConst _) _              = refl
concreteOp-icf Wasm32Simd128 OpAdd       (mkPair x0 x1) = cong (addN x0) (addN-zero-r x1)
concreteOp-icf Wasm32Simd128 OpSub       _              = refl
concreteOp-icf Wasm32Simd128 OpMul       (mkPair x0 x1) =
  compPath (mulAcc-eq x0 x1 0) (addN-zero-r (mulN x0 x1))
concreteOp-icf Wasm32Simd128 (OpConst c) _              = addN-zero-r c
concreteOp-icf SbpfV2        OpAdd       _              = refl
concreteOp-icf SbpfV2        OpSub       _              = refl
concreteOp-icf SbpfV2        OpMul       _              = refl
concreteOp-icf SbpfV2        (OpConst _) _              = refl
concreteOp-icf BareMetalNone OpAdd       (mkPair x0 x1) = cong (addN x0) (addN-zero-r x1)
concreteOp-icf BareMetalNone OpSub       _              = refl
concreteOp-icf BareMetalNone OpMul       (mkPair x0 x1) =
  compPath (mulAcc-eq x0 x1 0) (addN-zero-r (mulN x0 x1))
concreteOp-icf BareMetalNone (OpConst c) _              = addN-zero-r c

-- Concrete composed kernels: (x0 + x1) * (x0 + x1) and x0 * x1 + 7.
data ConcreteKernel : Type where
  kSquareSum : ConcreteKernel
  kMulAdd7   : ConcreteKernel

evalKernelSem : ConcreteKernel -> PairNat -> Nat
evalKernelSem kSquareSum p =
  let s = evalOpSem OpAdd p in mulN s s
evalKernelSem kMulAdd7 p =
  addN (evalOpSem OpMul p) (evalOpSem (OpConst 7) p)

evalKernelIsa : PairNat -> TargetIsa -> ConcreteKernel -> Nat
evalKernelIsa p isa kSquareSum =
  let s = evalConcrete isa OpAdd p
  in evalConcrete isa OpMul (mkPair s s)
evalKernelIsa p isa kMulAdd7 =
  let prod = evalConcrete isa OpMul p
      k7   = evalConcrete isa (OpConst 7) p
  in evalConcrete isa OpAdd (mkPair prod k7)

concreteKernel-icf :
  (t : TargetIsa) -> (k : ConcreteKernel) -> (p : PairNat) ->
  IsCompiledFrom t (evalKernelIsa p) k (evalKernelSem k p)
concreteKernel-icf t kSquareSum p =
  let hs = concreteOp-icf t OpAdd p
      s  = evalConcrete t OpAdd p
      hm = concreteOp-icf t OpMul (mkPair s s)
  in compPath hm (\ i -> mulN (hs i) (hs i))
concreteKernel-icf t kMulAdd7 p =
  let hp = concreteOp-icf t OpMul p
      h7 = concreteOp-icf t (OpConst 7) p
      ha = concreteOp-icf t OpAdd (mkPair (evalConcrete t OpMul p) (evalConcrete t (OpConst 7) p))
  in compPath ha (\ i -> addN (hp i) (h7 i))

-- Concrete cross-target parity via thm-cross-target-bit-exact-parity.
thm-concrete-kernel-x86-eq-neon :
  (k : ConcreteKernel) -> (p : PairNat) ->
  Path Nat (evalKernelIsa p X86_64Avx2 k) (evalKernelIsa p Aarch64Neon k)
thm-concrete-kernel-x86-eq-neon k p =
  thm-cross-target-bit-exact-parity X86_64Avx2 Aarch64Neon (evalKernelIsa p)
    k k (evalKernelSem k p)
    (concreteKernel-icf X86_64Avx2 k p)
    (concreteKernel-icf Aarch64Neon k p)

thm-concrete-kernel-neon-eq-wasm :
  (k : ConcreteKernel) -> (p : PairNat) ->
  Path Nat (evalKernelIsa p Aarch64Neon k) (evalKernelIsa p Wasm32Simd128 k)
thm-concrete-kernel-neon-eq-wasm k p =
  thm-cross-target-bit-exact-parity Aarch64Neon Wasm32Simd128 (evalKernelIsa p)
    k k (evalKernelSem k p)
    (concreteKernel-icf Aarch64Neon k p)
    (concreteKernel-icf Wasm32Simd128 k p)

thm-concrete-kernel-x86-eq-wasm :
  (k : ConcreteKernel) -> (p : PairNat) ->
  Path Nat (evalKernelIsa p X86_64Avx2 k) (evalKernelIsa p Wasm32Simd128 k)
thm-concrete-kernel-x86-eq-wasm k p =
  thm-parity-trans X86_64Avx2 Aarch64Neon Wasm32Simd128 (evalKernelIsa p)
    k k k
    (thm-concrete-kernel-x86-eq-neon k p)
    (thm-concrete-kernel-neon-eq-wasm k p)

-- Concrete instantiation of checkIcfDec using zicfCertMeta (146 bytes) and natEq.
thm-concrete-zicf-dec-sound-x86 :
  Path Nat (evalKernelIsa (mkPair 5 3) X86_64Avx2 kSquareSum) 64
thm-concrete-zicf-dec-sound-x86 =
  thm-untrusted-compiler-dec-sound
    X86_64Avx2 (evalKernelIsa (mkPair 5 3)) natEq natEq-sound
    (\ k -> k) (\ k -> evalKernelSem k (mkPair 5 3)) kSquareSum
    zicfCertMeta refl

-- Concrete mutant knockouts: OpAdd (8) vs OpSub (2) on (5, 3) cannot be equal.
thm-knockout-concrete-add-vs-sub :
  Path Nat
    (evalConcrete X86_64Avx2 OpAdd (mkPair 5 3))
    (evalConcrete X86_64Avx2 OpSub (mkPair 5 3)) ->
  Bot
thm-knockout-concrete-add-vs-sub p =
  true-neq-false (cong (\ v -> natEq v 8) p)

thm-knockout-concrete-add-vs-sub-cross-target :
  Path Nat
    (evalConcrete X86_64Avx2 OpAdd (mkPair 5 3))
    (evalConcrete Aarch64Neon OpSub (mkPair 5 3)) ->
  Bot
thm-knockout-concrete-add-vs-sub-cross-target p =
  true-neq-false (cong (\ v -> natEq v 8) p)

thm-knockout-concrete-add-vs-sub-wasm :
  Path Nat
    (evalConcrete Wasm32Simd128 OpAdd (mkPair 5 3))
    (evalConcrete Wasm32Simd128 OpSub (mkPair 5 3)) ->
  Bot
thm-knockout-concrete-add-vs-sub-wasm p =
  true-neq-false (cong (\ v -> natEq v 8) p)
