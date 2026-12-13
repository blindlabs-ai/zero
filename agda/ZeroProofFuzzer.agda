{-# OPTIONS --cubical --safe --guardedness #-}
module ZeroProofFuzzer where

open import Cubical.Foundations.Prelude
open import Agda.Builtin.Bool
open import Agda.Builtin.Nat
open import Agda.Builtin.String
open import ZeroTcbBasis
open VexRule

-- Pure 7-bit ASCII Cubical Agda proof + adversarial fuzzer compiler.
-- Imports ZeroTcbBasis as SSOT, derives 31 positive VEX/EVEX/F16C/FP64
-- vectors + 99 systematic adversarial knockout mutations, proves inside
-- Agda (--cubical --safe --guardedness) that 31/31 positive vectors are
-- accepted and 99/99 adversarial mutations are rejected, then renders
-- src/cli/agda_fuzzer_gen.rs directly via Agda's kernel normalizer.

div2 : Nat -> Nat
div2 zero = zero
div2 (suc zero) = zero
div2 (suc (suc n)) = suc (div2 n)

mod2 : Nat -> Nat
mod2 zero = zero
mod2 (suc zero) = suc zero
mod2 (suc (suc n)) = mod2 n

shrNat : Nat -> Nat -> Nat
shrNat zero m = m
shrNat (suc k) m = shrNat k (div2 m)

bitInMask : Nat -> Nat -> Bool
bitInMask idx mask = eqNat (mod2 (shrNat idx mask)) 1

firstSetBit : Nat -> Nat
firstSetBit m =
  if bitInMask 0 m then 0 else
  if bitInMask 1 m then 1 else
  if bitInMask 2 m then 2 else 3
  where
    if_then_else_ : {A : Type} -> Bool -> A -> A -> A
    if true then x else _ = x
    if false then _ else y = y

kindMaskEvex : Nat -> Bool
kindMaskEvex km = notB (bitInMask 0 km)

flipBit01 : Nat -> Nat
flipBit01 zero = 1
flipBit01 (suc _) = 0

record VexProbe : Type where
  constructor mkProbe
  field
    pCls : VexClass
    pMap : Nat
    pPp : Nat
    pL : Nat
    pW : Nat
    pOpc : Nat
    pEvex : Bool
    pRm : Nat
    pVd : Nat
    pExpect : Bool
    pTag : String

open VexProbe

rmModeOk : Nat -> Nat -> Nat -> Bool
rmModeOk zero _ _ = true
rmModeOk (suc zero) rm _ = eqNat rm 11
rmModeOk (suc (suc zero)) rm vd = eqNat rm vd
rmModeOk _ _ _ = false

matchesProbeRule : VexProbe -> VexRule -> Bool
matchesProbeRule p r =
  andB (eqVexClass (vCls r) (pCls p))
    (andB (eqNat (vMap r) (pMap p))
      (andB (bitInMask (pPp p) (vPpMask r))
        (andB (bitInMask (pL p) (vLMask r))
          (andB (eqNat (vW r) (pW p))
            (andB (eqNat (vOpc r) (pOpc p))
              (andB (bitInMask (kIdx (pEvex p)) (vKindMask r))
                (rmModeOk (vRmMode r) (pRm p) (pVd p))))))))
  where
    kIdx : Bool -> Nat
    kIdx false = 0
    kIdx true = 1

evalProbe : VexProbe -> Bool
evalProbe p = anyL (matchesProbeRule p) vexBasisTable

validRmFor : Nat -> Nat
validRmFor zero = 0
validRmFor (suc zero) = 11
validRmFor (suc (suc zero)) = 5
validRmFor _ = 0

validVdFor : Nat -> Nat
validVdFor (suc (suc zero)) = 5
validVdFor _ = 0

mkPositive : VexRule -> VexProbe
mkPositive r =
  mkProbe (vCls r) (vMap r) (firstSetBit (vPpMask r)) (firstSetBit (vLMask r))
    (vW r) (vOpc r) (kindMaskEvex (vKindMask r))
    (validRmFor (vRmMode r)) (validVdFor (vRmMode r)) true "pos_valid"

mkFlipW : VexRule -> VexProbe
mkFlipW r =
  mkProbe (vCls r) (vMap r) (firstSetBit (vPpMask r)) (firstSetBit (vLMask r))
    (flipBit01 (vW r)) (vOpc r) (kindMaskEvex (vKindMask r))
    (validRmFor (vRmMode r)) (validVdFor (vRmMode r)) false "adv_flip_w"

mkBadMap0 : VexRule -> VexProbe
mkBadMap0 r =
  mkProbe (vCls r) 0 (firstSetBit (vPpMask r)) (firstSetBit (vLMask r))
    (vW r) (vOpc r) (kindMaskEvex (vKindMask r))
    (validRmFor (vRmMode r)) (validVdFor (vRmMode r)) false "adv_bad_map0"

filterMapL : {A B : Type} -> (A -> ListA B) -> ListA A -> ListA B
filterMapL _ nil = nil
filterMapL f (x ::a xs) = catL (f x) (filterMapL f xs)

mkLoadStorePun : VexRule -> ListA VexProbe
mkLoadStorePun r = go (vCls r)
  where
    go : VexClass -> ListA VexProbe
    go VLoadMem =
      mkProbe VStoreMem (vMap r) (firstSetBit (vPpMask r)) (firstSetBit (vLMask r))
        (vW r) (vOpc r) (kindMaskEvex (vKindMask r)) 0 0 false "adv_load_as_store" ::a nil
    go VStoreMem =
      mkProbe VLoadMem (vMap r) (firstSetBit (vPpMask r)) (firstSetBit (vLMask r))
        (vW r) (vOpc r) (kindMaskEvex (vKindMask r)) 0 0 false "adv_store_as_load" ::a nil
    go _ = nil

mkFmaPrecisionPun : VexRule -> ListA VexProbe
mkFmaPrecisionPun r = go (vCls r)
  where
    go : VexClass -> ListA VexProbe
    go VFmaF32S =
      mkProbe VFmaF64S (vMap r) (firstSetBit (vPpMask r)) (firstSetBit (vLMask r))
        (vW r) (vOpc r) (kindMaskEvex (vKindMask r)) 0 0 false "adv_f32s_as_f64s" ::a nil
    go VFmaF32P =
      mkProbe VFmaF64P (vMap r) (firstSetBit (vPpMask r)) (firstSetBit (vLMask r))
        (vW r) (vOpc r) (kindMaskEvex (vKindMask r)) 0 0 false "adv_f32p_as_f64p" ::a nil
    go VFmaF64S =
      mkProbe VFmaF32S (vMap r) (firstSetBit (vPpMask r)) (firstSetBit (vLMask r))
        (vW r) (vOpc r) (kindMaskEvex (vKindMask r)) 0 0 false "adv_f64s_as_f32s" ::a nil
    go VFmaF64P =
      mkProbe VFmaF32P (vMap r) (firstSetBit (vPpMask r)) (firstSetBit (vLMask r))
        (vW r) (vOpc r) (kindMaskEvex (vKindMask r)) 0 0 false "adv_f64p_as_f32p" ::a nil
    go _ = nil

mkEvexOnF64Fma : VexRule -> ListA VexProbe
mkEvexOnF64Fma r = go (vCls r)
  where
    go : VexClass -> ListA VexProbe
    go VFmaF64S =
      mkProbe VFmaF64S (vMap r) (firstSetBit (vPpMask r)) (firstSetBit (vLMask r))
        (vW r) (vOpc r) true 0 0 false "adv_evex_on_f64s" ::a nil
    go VFmaF64P =
      mkProbe VFmaF64P (vMap r) (firstSetBit (vPpMask r)) (firstSetBit (vLMask r))
        (vW r) (vOpc r) true 0 0 false "adv_evex_on_f64p" ::a nil
    go _ = nil

mkBadRmMode : VexRule -> ListA VexProbe
mkBadRmMode r = go (vRmMode r)
  where
    go : Nat -> ListA VexProbe
    go (suc zero) =
      mkProbe (vCls r) (vMap r) (firstSetBit (vPpMask r)) (firstSetBit (vLMask r))
        (vW r) (vOpc r) (kindMaskEvex (vKindMask r)) 7 3 false "adv_bad_rm11" ::a nil
    go (suc (suc zero)) =
      mkProbe (vCls r) (vMap r) (firstSetBit (vPpMask r)) (firstSetBit (vLMask r))
        (vW r) (vOpc r) (kindMaskEvex (vKindMask r)) 4 5 false "adv_bad_rm_vd" ::a nil
    go _ = nil

positiveProbes : ListA VexProbe
positiveProbes = mapL mkPositive vexBasisTable

adversarialProbes : ListA VexProbe
adversarialProbes =
  catL (mapL mkFlipW vexBasisTable)
    (catL (mapL mkBadMap0 vexBasisTable)
      (catL (filterMapL mkLoadStorePun vexBasisTable)
        (catL (filterMapL mkFmaPrecisionPun vexBasisTable)
          (catL (filterMapL mkEvexOnF64Fma vexBasisTable)
                (filterMapL mkBadRmMode vexBasisTable)))))

allFuzzerProbes : ListA VexProbe
allFuzzerProbes = catL positiveProbes adversarialProbes

-- Formally proved inside Agda (--cubical --safe --guardedness):
thm-positive-count-31 : Path Nat (lenL positiveProbes) 31
thm-positive-count-31 = refl

thm-adversarial-count-99 : Path Nat (lenL adversarialProbes) 99
thm-adversarial-count-99 = refl

thm-total-probes-130 : Path Nat (lenL allFuzzerProbes) 130
thm-total-probes-130 = refl

thm-positive-all-accepted : Path Bool (allL evalProbe positiveProbes) true
thm-positive-all-accepted = refl

thm-adversarial-all-rejected :
  Path Bool (allL (\ p -> notB (evalProbe p)) adversarialProbes) true
thm-adversarial-all-rejected = refl

-- Direct --safe Agda Kernel Rust Fuzzer Extraction (zero external compiler).
showClsTag : VexClass -> String
showClsTag VLoadMem = "0"
showClsTag VLoadReg = "1"
showClsTag VStoreMem = "2"
showClsTag VFmaF32S = "3"
showClsTag VFmaF32P = "4"
showClsTag VFmaF64S = "5"
showClsTag VFmaF64P = "6"

renderProbeEntry : VexProbe -> String
renderProbeEntry p =
  "    AgdaFuzzVector { cls_tag: " ++s showClsTag (pCls p)
  ++s ", map: " ++s primShowNat (pMap p)
  ++s ", pp: " ++s primShowNat (pPp p)
  ++s ", l: " ++s primShowNat (pL p)
  ++s ", w: " ++s primShowNat (pW p)
  ++s ", opc: " ++s primShowNat (pOpc p)
  ++s ", evex: " ++s showBool (pEvex p)
  ++s ", rm: " ++s primShowNat (pRm p)
  ++s ", vd: " ++s primShowNat (pVd p)
  ++s ", expect_accept: " ++s showBool (pExpect p)
  ++s ", tag: \"" ++s pTag p ++s "\" },\n"

renderAgdaFuzzerRust : String
renderAgdaFuzzerRust =
  "// GENERATED DIRECTLY BY CUBICAL AGDA (--cubical --safe --guardedness)\n"
  ++s "// Source: agda/ZeroProofFuzzer.agda -- DO NOT HAND-EDIT.\n\n"
  ++s "#[derive(Clone, Copy, Debug, PartialEq, Eq)]\n"
  ++s "pub struct AgdaFuzzVector {\n"
  ++s "    pub cls_tag: u8,\n    pub map: u8,\n    pub pp: u8,\n    pub l: u8,\n"
  ++s "    pub w: u8,\n    pub opc: u8,\n    pub evex: bool,\n    pub rm: u8,\n"
  ++s "    pub vd: u8,\n    pub expect_accept: bool,\n    pub tag: &'static str,\n}\n\n"
  ++s "pub const AGDA_FUZZ_POSITIVE_COUNT: usize = 31;\n"
  ++s "pub const AGDA_FUZZ_ADVERSARIAL_COUNT: usize = 99;\n\n"
  ++s "pub const AGDA_VEX_FUZZ_VECTORS: &[AgdaFuzzVector] = &[\n"
  ++s concatS (mapL renderProbeEntry allFuzzerProbes)
  ++s "];\n"
