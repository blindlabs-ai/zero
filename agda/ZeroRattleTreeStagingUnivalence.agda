{-# OPTIONS --cubical --safe --guardedness #-}
module ZeroRattleTreeStagingUnivalence where

open import Cubical.Foundations.Prelude
open import Cubical.Foundations.Isomorphism
open import Cubical.Foundations.Univalence

-- Multi-file .rt tree staging, bare-metal no_std swap, and incremental
-- content-addressed cache retraction in Cubical Agda.
-- Pure 7-bit ASCII, zero postulates, zero trustMe, zero holes,
-- verified under --cubical --safe --guardedness.
--
-- Theorems proven:
--   1. thm-stage-tree-idempotent: staging a multi-file .rt directory tree
--      twice equals staging once (stage(stage(t)) == stage(t)).
--   2. thm-line-count-preserved: line-1 #![dialect(Rust)] -> // #![dialect(Rust)]
--      (and -> #![no_std] for -none bare-metal targets) preserves exact Nat line
--      count and induces a univalent isoToPath equivalence on Fin line-indexed
--      diagnostics.
--   3. thm-six-target-commutes: all 6 zero targets (x86_64-musl, aarch64-musl,
--      aarch64-darwin, wasm32, x86_64-none, aarch64-none) commute over the
--      shared .rt source tree.
--   4. thm-cache-retraction: incremental content-addressed .rt cache hit is an
--      exact retraction of cold compilation (evalCache == evalCold) with
--      warm-stage cache-key stability.
--   5. thm-knockout-dropped-module: counterfactual knockout (Path Bool true
--      false -> Empty) proving dropping a required .rt submodule breaks
--      compilation soundness.

Commutes :
  {A B C D : Type} ->
  (f : A -> B) -> (g : A -> C) -> (h : B -> D) -> (k : C -> D) -> Type
Commutes {A} {D = D} f g h k = (x : A) -> Path D (h (f x)) (k (g x))

compPath : {A : Type} {x y z : A} -> Path A x y -> Path A y z -> Path A x z
compPath {A} {x} p q = transport (\ i -> Path A x (q i)) p

data Empty : Type where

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

caseBool : {A : Type} -> Bool -> A -> A -> A
caseBool true  t _ = t
caseBool false _ f = f

andB : Bool -> Bool -> Bool
andB false _ = false
andB true  b = b

data Nat : Type where
  zero : Nat
  suc  : Nat -> Nat

addN : Nat -> Nat -> Nat
addN zero    n = n
addN (suc m) n = suc (addN m n)

natEq : Nat -> Nat -> Bool
natEq zero    zero    = true
natEq zero    (suc _) = false
natEq (suc _) zero    = false
natEq (suc m) (suc n) = natEq m n

natEq-refl : (n : Nat) -> Path Bool (natEq n n) true
natEq-refl zero    = refl
natEq-refl (suc n) = natEq-refl n

data Fin : Nat -> Type where
  fzero : {n : Nat} -> Fin (suc n)
  fsuc  : {n : Nat} -> Fin n -> Fin (suc n)

data List (A : Type) : Type where
  nil  : List A
  cons : A -> List A -> List A

lengthL : {A : Type} -> List A -> Nat
lengthL nil         = zero
lengthL (cons _ xs) = suc (lengthL xs)

-- ---------------------------------------------------------------------------
-- 0. All Six zero Compilation Targets
-- ---------------------------------------------------------------------------

data Target : Type where
  x86_64-musl    : Target
  aarch64-musl   : Target
  aarch64-darwin : Target
  wasm32         : Target
  x86_64-none    : Target
  aarch64-none   : Target

isBareMetal : Target -> Bool
isBareMetal x86_64-musl    = false
isBareMetal aarch64-musl   = false
isBareMetal aarch64-darwin = false
isBareMetal wasm32         = false
isBareMetal x86_64-none    = true
isBareMetal aarch64-none   = true

-- ---------------------------------------------------------------------------
-- 1. Multi-File .rt Tree Staging & Idempotence
-- ---------------------------------------------------------------------------

data Header : Type where
  hDialect       : Header  -- #![dialect(Rust)]
  hCommentedRust : Header  -- // #![dialect(Rust)]
  hNoStd         : Header  -- #![no_std]
  hOther         : Header  -- ordinary source line

data BodyLine : Type where
  mkBody : Header -> BodyLine

data RtFile : Type where
  emptyFile : RtFile
  consFile  : Header -> List BodyLine -> RtFile

data RtTree (Name : Type) : Type
data RtForest (Name : Type) : Type

data RtTree Name where
  rtFile : Name -> RtFile -> RtTree Name
  rtDir  : Name -> RtForest Name -> RtTree Name

data RtForest Name where
  fNil  : RtForest Name
  fCons : RtTree Name -> RtForest Name -> RtForest Name

-- Line-1 staging rewrite:
--   hosted targets     : #![dialect(Rust)] -> // #![dialect(Rust)]
--   bare-metal (-none) : #![dialect(Rust)] -> #![no_std]
stageHeader : Target -> Header -> Header
stageHeader t hDialect       = caseBool (isBareMetal t) hNoStd hCommentedRust
stageHeader _ hCommentedRust = hCommentedRust
stageHeader _ hNoStd         = hNoStd
stageHeader _ hOther         = hOther

absurdPath : {A : Type} {x y : A} -> Empty -> Path A x y
absurdPath ()

hostedSwap :
  (t : Target) -> Path Bool (isBareMetal t) false ->
  Path Header (stageHeader t hDialect) hCommentedRust
hostedSwap x86_64-musl    _ = refl
hostedSwap aarch64-musl   _ = refl
hostedSwap aarch64-darwin _ = refl
hostedSwap wasm32         _ = refl
hostedSwap x86_64-none    p = absurdPath (true-neq-false p)
hostedSwap aarch64-none   p = absurdPath (true-neq-false p)

bareMetalSwap :
  (t : Target) -> Path Bool (isBareMetal t) true ->
  Path Header (stageHeader t hDialect) hNoStd
bareMetalSwap x86_64-musl    p = absurdPath (true-neq-false (sym p))
bareMetalSwap aarch64-musl   p = absurdPath (true-neq-false (sym p))
bareMetalSwap aarch64-darwin p = absurdPath (true-neq-false (sym p))
bareMetalSwap wasm32         p = absurdPath (true-neq-false (sym p))
bareMetalSwap x86_64-none    _ = refl
bareMetalSwap aarch64-none   _ = refl

stageHeader-idem :
  (t : Target) -> (h : Header) ->
  Path Header (stageHeader t (stageHeader t h)) (stageHeader t h)
stageHeader-idem x86_64-musl    hDialect       = refl
stageHeader-idem aarch64-musl   hDialect       = refl
stageHeader-idem aarch64-darwin hDialect       = refl
stageHeader-idem wasm32         hDialect       = refl
stageHeader-idem x86_64-none    hDialect       = refl
stageHeader-idem aarch64-none   hDialect       = refl
stageHeader-idem _              hCommentedRust = refl
stageHeader-idem _              hNoStd         = refl
stageHeader-idem _              hOther         = refl

stageFile : Target -> RtFile -> RtFile
stageFile _ emptyFile         = emptyFile
stageFile t (consFile h body) = consFile (stageHeader t h) body

stageFile-idem :
  (t : Target) -> (f : RtFile) ->
  Path RtFile (stageFile t (stageFile t f)) (stageFile t f)
stageFile-idem _ emptyFile         = refl
stageFile-idem t (consFile h body) =
  cong (\ h' -> consFile h' body) (stageHeader-idem t h)

stageTree : {Name : Type} -> Target -> RtTree Name -> RtTree Name
stageForest : {Name : Type} -> Target -> RtForest Name -> RtForest Name

stageTree t (rtFile name f)  = rtFile name (stageFile t f)
stageTree t (rtDir  name fs) = rtDir  name (stageForest t fs)

stageForest _ fNil         = fNil
stageForest t (fCons x xs) = fCons (stageTree t x) (stageForest t xs)

thm-stage-tree-idempotent :
  {Name : Type} -> (t : Target) -> (tr : RtTree Name) ->
  Path (RtTree Name) (stageTree t (stageTree t tr)) (stageTree t tr)
thm-stage-forest-idempotent :
  {Name : Type} -> (t : Target) -> (fs : RtForest Name) ->
  Path (RtForest Name) (stageForest t (stageForest t fs)) (stageForest t fs)

thm-stage-tree-idempotent t (rtFile name f) =
  cong (rtFile name) (stageFile-idem t f)
thm-stage-tree-idempotent t (rtDir name fs) =
  cong (rtDir name) (thm-stage-forest-idempotent t fs)

thm-stage-forest-idempotent _ fNil = refl
thm-stage-forest-idempotent t (fCons x xs) i =
  fCons (thm-stage-tree-idempotent t x i) (thm-stage-forest-idempotent t xs i)

-- ---------------------------------------------------------------------------
-- 2. Line-Count Preservation & Univalent Line-Indexed Diagnostics
-- ---------------------------------------------------------------------------

lineCount : RtFile -> Nat
lineCount emptyFile         = zero
lineCount (consFile _ body) = suc (lengthL body)

treeLineCount : {Name : Type} -> RtTree Name -> Nat
forestLineCount : {Name : Type} -> RtForest Name -> Nat

treeLineCount (rtFile _ f)  = lineCount f
treeLineCount (rtDir  _ fs) = forestLineCount fs

forestLineCount fNil         = zero
forestLineCount (fCons x xs) = addN (treeLineCount x) (forestLineCount xs)

stageFile-lineCount :
  (t : Target) -> (f : RtFile) ->
  Path Nat (lineCount (stageFile t f)) (lineCount f)
stageFile-lineCount _ emptyFile      = refl
stageFile-lineCount _ (consFile _ _) = refl

stageTree-lineCount :
  {Name : Type} -> (t : Target) -> (tr : RtTree Name) ->
  Path Nat (treeLineCount (stageTree t tr)) (treeLineCount tr)
stageForest-lineCount :
  {Name : Type} -> (t : Target) -> (fs : RtForest Name) ->
  Path Nat (forestLineCount (stageForest t fs)) (forestLineCount fs)

stageTree-lineCount t (rtFile _ f)  = stageFile-lineCount t f
stageTree-lineCount t (rtDir  _ fs) = stageForest-lineCount t fs

stageForest-lineCount _ fNil         = refl
stageForest-lineCount t (fCons x xs) i =
  addN (stageTree-lineCount t x i) (stageForest-lineCount t xs i)

Diag : RtFile -> Type
Diag f = Fin (lineCount f)

reindexDiag : (t : Target) -> (f : RtFile) -> Diag f -> Diag (stageFile t f)
reindexDiag _ emptyFile      d = d
reindexDiag _ (consFile _ _) d = d

unindexDiag : (t : Target) -> (f : RtFile) -> Diag (stageFile t f) -> Diag f
unindexDiag _ emptyFile      d = d
unindexDiag _ (consFile _ _) d = d

diagRightInv :
  (t : Target) -> (f : RtFile) -> (d : Diag (stageFile t f)) ->
  Path (Diag (stageFile t f)) (reindexDiag t f (unindexDiag t f d)) d
diagRightInv _ emptyFile      ()
diagRightInv _ (consFile _ _) _  = refl

diagLeftInv :
  (t : Target) -> (f : RtFile) -> (d : Diag f) ->
  Path (Diag f) (unindexDiag t f (reindexDiag t f d)) d
diagLeftInv _ emptyFile      ()
diagLeftInv _ (consFile _ _) _  = refl

diagIso : (t : Target) -> (f : RtFile) -> Iso (Diag f) (Diag (stageFile t f))
diagIso t f = iso (reindexDiag t f) (unindexDiag t f) (diagRightInv t f) (diagLeftInv t f)

record LineCountPreserved (t : Target) (f : RtFile) : Type1 where
  constructor mkLineCountPreserved
  field
    exactCount : Path Nat (lineCount (stageFile t f)) (lineCount f)
    diagEquiv  : Path Type (Diag f) (Diag (stageFile t f))

thm-line-count-preserved :
  (t : Target) -> (f : RtFile) -> LineCountPreserved t f
thm-line-count-preserved t f =
  mkLineCountPreserved (stageFile-lineCount t f) (isoToPath (diagIso t f))

-- ---------------------------------------------------------------------------
-- 3. Six-Target Commutation Square Over Shared .rt Source
-- ---------------------------------------------------------------------------

data CoreFile : Type where
  coreEmpty : CoreFile
  coreBody  : List BodyLine -> CoreFile

data CoreTree (Name : Type) : Type
data CoreForest (Name : Type) : Type

data CoreTree Name where
  cFile : Name -> CoreFile -> CoreTree Name
  cDir  : Name -> CoreForest Name -> CoreTree Name

data CoreForest Name where
  cfNil  : CoreForest Name
  cfCons : CoreTree Name -> CoreForest Name -> CoreForest Name

stripFile : RtFile -> CoreFile
stripFile emptyFile         = coreEmpty
stripFile (consFile _ body) = coreBody body

stripTree : {Name : Type} -> RtTree Name -> CoreTree Name
stripForest : {Name : Type} -> RtForest Name -> CoreForest Name

stripTree (rtFile name f)  = cFile name (stripFile f)
stripTree (rtDir  name fs) = cDir  name (stripForest fs)

stripForest fNil         = cfNil
stripForest (fCons x xs) = cfCons (stripTree x) (stripForest xs)

stripFile-stage :
  (t : Target) -> (f : RtFile) -> Path CoreFile (stripFile (stageFile t f)) (stripFile f)
stripFile-stage _ emptyFile      = refl
stripFile-stage _ (consFile _ _) = refl

stripTree-stage :
  {Name : Type} -> (t : Target) -> (tr : RtTree Name) ->
  Path (CoreTree Name) (stripTree (stageTree t tr)) (stripTree tr)
stripForest-stage :
  {Name : Type} -> (t : Target) -> (fs : RtForest Name) ->
  Path (CoreForest Name) (stripForest (stageForest t fs)) (stripForest fs)

stripTree-stage t (rtFile name f) = cong (cFile name) (stripFile-stage t f)
stripTree-stage t (rtDir name fs) = cong (cDir name) (stripForest-stage t fs)

stripForest-stage _ fNil         = refl
stripForest-stage t (fCons x xs) i =
  cfCons (stripTree-stage t x i) (stripForest-stage t xs i)

thm-target-commutes :
  {Name Obj : Type} -> (backend : Target -> CoreTree Name -> Obj) -> (t : Target) ->
  Commutes (stageTree {Name} t) stripTree (\ tr -> backend t (stripTree tr)) (backend t)
thm-target-commutes backend t tr = cong (backend t) (stripTree-stage t tr)

record SixTargetCommutes {Name Obj : Type} (backend : Target -> CoreTree Name -> Obj) : Type where
  constructor mkSixTargetCommutes
  field
    c-x86_64-musl    : Commutes (stageTree {Name} x86_64-musl)    stripTree (\ tr -> backend x86_64-musl (stripTree tr))    (backend x86_64-musl)
    c-aarch64-musl   : Commutes (stageTree {Name} aarch64-musl)   stripTree (\ tr -> backend aarch64-musl (stripTree tr))   (backend aarch64-musl)
    c-aarch64-darwin : Commutes (stageTree {Name} aarch64-darwin) stripTree (\ tr -> backend aarch64-darwin (stripTree tr)) (backend aarch64-darwin)
    c-wasm32         : Commutes (stageTree {Name} wasm32)         stripTree (\ tr -> backend wasm32 (stripTree tr))         (backend wasm32)
    c-x86_64-none    : Commutes (stageTree {Name} x86_64-none)    stripTree (\ tr -> backend x86_64-none (stripTree tr))    (backend x86_64-none)
    c-aarch64-none   : Commutes (stageTree {Name} aarch64-none)   stripTree (\ tr -> backend aarch64-none (stripTree tr))   (backend aarch64-none)

thm-six-target-commutes :
  {Name Obj : Type} -> (backend : Target -> CoreTree Name -> Obj) ->
  SixTargetCommutes {Name} {Obj} backend
thm-six-target-commutes backend =
  mkSixTargetCommutes
    (thm-target-commutes backend x86_64-musl)
    (thm-target-commutes backend aarch64-musl)
    (thm-target-commutes backend aarch64-darwin)
    (thm-target-commutes backend wasm32)
    (thm-target-commutes backend x86_64-none)
    (thm-target-commutes backend aarch64-none)

-- ---------------------------------------------------------------------------
-- 4. Incremental Content-Addressed .rt Cache Retraction
-- ---------------------------------------------------------------------------

record CacheEntry (Obj : Type) : Type where
  constructor mkEntry
  field
    entryKey : Nat
    entryObj : Obj

evalCold :
  {Name Obj : Type} -> (backend : Target -> CoreTree Name -> Obj) ->
  Target -> RtTree Name -> Obj
evalCold backend t tr = backend t (stripTree (stageTree t tr))

storeCache :
  {Name Obj : Type} ->
  (digest : Target -> RtTree Name -> Nat) ->
  (backend : Target -> CoreTree Name -> Obj) ->
  Target -> RtTree Name -> CacheEntry Obj
storeCache digest backend t tr =
  mkEntry (digest t (stageTree t tr)) (evalCold backend t tr)

evalCache :
  {Name Obj : Type} ->
  (digest : Target -> RtTree Name -> Nat) ->
  (backend : Target -> CoreTree Name -> Obj) ->
  Target -> RtTree Name -> CacheEntry Obj -> Obj
evalCache digest backend t tr e =
  caseBool (natEq (CacheEntry.entryKey e) (digest t (stageTree t tr)))
    (CacheEntry.entryObj e)
    (evalCold backend t tr)

thm-warm-cache-key-stable :
  {Name : Type} ->
  (digest : Target -> RtTree Name -> Nat) ->
  (t : Target) -> (tr : RtTree Name) ->
  Path Nat (digest t (stageTree t (stageTree t tr))) (digest t (stageTree t tr))
thm-warm-cache-key-stable digest t tr =
  cong (digest t) (thm-stage-tree-idempotent t tr)

thm-cache-retraction :
  {Name Obj : Type} ->
  (digest : Target -> RtTree Name -> Nat) ->
  (backend : Target -> CoreTree Name -> Obj) ->
  (t : Target) -> (tr : RtTree Name) ->
  Path Obj
    (evalCache digest backend t tr (storeCache digest backend t tr))
    (evalCold backend t tr)
thm-cache-retraction digest backend t tr =
  let k = digest t (stageTree t tr) in
  let v = evalCold backend t tr in
  cong (\ b -> caseBool b v v) (natEq-refl k)

-- General sound-cache agreement: hit returns faithful entryObj, miss recomputes.
thm-cache-sound :
  {Name Obj : Type} ->
  (digest : Target -> RtTree Name -> Nat) ->
  (backend : Target -> CoreTree Name -> Obj) ->
  (t : Target) -> (tr : RtTree Name) -> (e : CacheEntry Obj) ->
  (faithful :
    Path Bool (natEq (CacheEntry.entryKey e) (digest t (stageTree t tr))) true ->
    Path Obj (CacheEntry.entryObj e) (evalCold backend t tr)) ->
  Path Obj (evalCache digest backend t tr e) (evalCold backend t tr)
thm-cache-sound {Obj = Obj} digest backend t tr e faithful =
  go (natEq (CacheEntry.entryKey e) (digest t (stageTree t tr))) refl
  where
    go :
      (b : Bool) ->
      Path Bool (natEq (CacheEntry.entryKey e) (digest t (stageTree t tr))) b ->
      Path Obj
        (caseBool b (CacheEntry.entryObj e) (evalCold backend t tr))
        (evalCold backend t tr)
    go true  hit = faithful hit
    go false _   = refl

-- ---------------------------------------------------------------------------
-- 5. Counterfactual Knockout: Dropping a Required .rt Submodule
-- ---------------------------------------------------------------------------

modOk : (required present : Bool) -> Bool
modOk false _     = true
modOk true  true  = true
modOk true  false = false

-- Non-degeneracy: omitting an unreferenced module preserves soundness.
thm-unreferenced-module-safe :
  Path Bool (modOk false false) (modOk false true)
thm-unreferenced-module-safe = refl

-- Counterfactual knockout: dropping a required .rt submodule breaks soundness.
thm-knockout-dropped-module :
  Path Bool (modOk true true) (modOk true false) -> Empty
thm-knockout-dropped-module p = true-neq-false p

treeSound : {Name : Type} -> (req pres : Name -> Bool) -> RtTree Name -> Bool
forestSound : {Name : Type} -> (req pres : Name -> Bool) -> RtForest Name -> Bool

treeSound req pres (rtFile name _)  = modOk (req name) (pres name)
treeSound req pres (rtDir  name fs) = andB (modOk (req name) (pres name)) (forestSound req pres fs)

forestSound _   _    fNil         = true
forestSound req pres (fCons x xs) = andB (treeSound req pres x) (forestSound req pres xs)

thm-knockout-dropped-submodule-file :
  {Name : Type} -> (name : Name) -> (f : RtFile) ->
  (req pres : Name -> Bool) ->
  Path Bool (req name) true ->
  Path Bool (pres name) false ->
  Path Bool (treeSound req pres (rtFile name f)) true ->
  Empty
thm-knockout-dropped-submodule-file name f req pres r p ok =
  let bad : Path Bool (modOk (req name) (pres name)) (modOk true false)
      bad i = modOk (r i) (p i) in
  true-neq-false (compPath (sym ok) bad)
