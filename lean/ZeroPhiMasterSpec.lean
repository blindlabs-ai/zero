/-
  ZeroPhiMasterSpec.lean -- Standalone Init-only Lean 4.36.0 Master
  Parametric 0D-to-1D Functor (`PhiFunctor0D`), Universal Subspace Chunk
  Equivalence, 0D Dispatch-Admissibility Dominance, 6 Prior Proof Subspace
  Coverages, 4 Qdrant Vector Kernel Subspace Coverages, and Negative Knockouts.

  Constraints:
  - Lean 4 Init only (zero external packages or imports).
  - Pure constructive/standard proofs only: zero proof placeholders, zero
    custom postulates, and zero kernel-reduction bypasses.
  - Pure 7-bit ASCII only.
-/

namespace ZeroPhiMasterSpec

-- ============================================================================
-- 1. Unified Parametric 0D-to-1D Functor & Execution Semantics
-- ============================================================================

/-- Parametric 0D-to-1D Functor unifying reduction accumulation,
    early-exit mismatch, and neutral identity `e`
    inside a single associative monoid carrier `M`. -/
structure PhiFunctor0D (In M Out : Type) where
  map0d : In -> M
  op : M -> M -> M
  e : M
  proj : M -> Out
  op_assoc : forall a b c : M, op (op a b) c = op a (op b c)
  op_left_id : forall a : M, op e a = a
  op_right_id : forall a : M, op a e = a

/-- Sequential 0D-to-1D fold over an arbitrary input list `xs`. -/
def evalSeq {In M Out : Type} (F : PhiFunctor0D In M Out) (xs : List In) : Out :=
  F.proj (List.foldl F.op F.e (xs.map F.map0d))

/-- Strip-mined `w`-wide chunked fold loop with structural chunk fuel. -/
def evalChunkLoop {In M Out : Type} (F : PhiFunctor0D In M Out)
    (w chunks : Nat) (acc : M) (xs : List In) : M :=
  match chunks with
  | 0 => List.foldl F.op acc (xs.map F.map0d)
  | m + 1 =>
    evalChunkLoop F w m
      (F.op acc (List.foldl F.op F.e ((xs.take w).map F.map0d)))
      (xs.drop w)

/-- Chunked/strip-mined `w`-wide SIMD + scalar tail evaluation of `F`. -/
def evalChunk {In M Out : Type} (F : PhiFunctor0D In M Out)
    (w : Nat) (xs : List In) : Out :=
  if w = 0 then evalSeq F xs
  else F.proj (evalChunkLoop F w (xs.length / w) F.e xs)

/-- 3-accumulator Product Monoid combinator (`M1 x M2 x M3`) executing
    three independent `PhiFunctor0D` channels in one fused pass. -/
def prodPhi3 {In M1 M2 M3 Out : Type}
    (F1 : PhiFunctor0D In M1 M1)
    (F2 : PhiFunctor0D In M2 M2)
    (F3 : PhiFunctor0D In M3 M3)
    (proj3 : M1 -> M2 -> M3 -> Out) :
    PhiFunctor0D In (Prod M1 (Prod M2 M3)) Out where
  map0d := fun x => (F1.map0d x, (F2.map0d x, F3.map0d x))
  op := fun a b => (F1.op a.1 b.1, (F2.op a.2.1 b.2.1, F3.op a.2.2 b.2.2))
  e := (F1.e, (F2.e, F3.e))
  proj := fun m => proj3 m.1 m.2.1 m.2.2
  op_assoc := fun a b c => by
    simp only [F1.op_assoc, F2.op_assoc, F3.op_assoc]
  op_left_id := fun a => by
    simp only [F1.op_left_id, F2.op_left_id, F3.op_left_id]
  op_right_id := fun a => by
    simp only [F1.op_right_id, F2.op_right_id, F3.op_right_id]

/-- Chunked evaluation of a 3-accumulator Product Monoid. -/
def evalProduct {In M1 M2 M3 Out : Type}
    (F1 : PhiFunctor0D In M1 M1)
    (F2 : PhiFunctor0D In M2 M2)
    (F3 : PhiFunctor0D In M3 M3)
    (proj3 : M1 -> M2 -> M3 -> Out)
    (w : Nat) (xs : List In) : Out :=
  evalChunk (prodPhi3 F1 F2 F3 proj3) w xs

-- ============================================================================
-- 2. Vacuum Cost Model & 0D Admissibility Gate
-- ============================================================================

/-- Cost summary governing the `0D` boundary (`len = 0..1`) vs `1D` (`len >= w`).
    `c0d_scalar`: scalar baseline floor at `len = 0..1` and per-element cost.
    `c_guard_tax`: one-time branch/dispatch overhead of hybrid `0D -> 1D` entry.
    `c_vec_step`: cost of one `w`-wide SIMD chunk iteration. -/
structure DispatchCost where
  c0d_scalar : Nat
  c_guard_tax : Nat
  c_vec_step : Nat
  deriving DecidableEq, Repr

/-- Exact scalar baseline cost for length `n` (preserving `len = 0..1` floor). -/
def scalarBaselineCost (vc : DispatchCost) (n : Nat) : Nat :=
  if n = 0 then vc.c0d_scalar else n * vc.c0d_scalar

/-- Unified `0D -> 1D` dispatch cost for length `n` and chunk width `w`. -/
def unifiedDispatchCost (vc : DispatchCost) (w n : Nat) : Nat :=
  if w = 0 then scalarBaselineCost vc n
  else if n < w then scalarBaselineCost vc n + vc.c_guard_tax
  else vc.c_guard_tax + (n / w) * vc.c_vec_step + (n % w) * vc.c0d_scalar

/-- `0D` Vacuum-Admissibility Gate:
    1) positive SIMD width `0 < w`,
    2) `0D` boundary `len = 0..1` achieves `>= 0.99x` (`99 * (c0d + tax) <= 100 * c0d`),
    3) `1D` vector step + guard tax beats `w` scalar iterations. -/
def dispatchAdmissible (vc : DispatchCost) (w : Nat) : Bool :=
  decide (0 < w) &&
  decide (99 * (vc.c0d_scalar + vc.c_guard_tax) <= 100 * vc.c0d_scalar) &&
  decide (vc.c_vec_step + vc.c_guard_tax <= w * vc.c0d_scalar)

/-- Fail-closed gated evaluator: uses `evalChunk` iff `dispatchAdmissible`,
    else retains pure scalar `evalSeq` without hybrid dispatch tax. -/
def evalGated {In M Out : Type} (F : PhiFunctor0D In M Out)
    (vc : DispatchCost) (w : Nat) (xs : List In) : Out :=
  if dispatchAdmissible vc w then evalChunk F w xs else evalSeq F xs

/-- Cost of gated evaluation across all input lengths `n`. -/
def gatedCost (vc : DispatchCost) (w n : Nat) : Nat :=
  if dispatchAdmissible vc w then unifiedDispatchCost vc w n else scalarBaselineCost vc n

-- ============================================================================
-- 3. Universal Master Theorems (Chunk Equivalence & Vacuum Dominance)
-- ============================================================================

theorem foldl_append_eq {M : Type} (op : M -> M -> M) (acc : M) (xs ys : List M) :
    List.foldl op acc (xs ++ ys) = List.foldl op (List.foldl op acc xs) ys := by
  induction xs generalizing acc with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.cons_append, List.foldl_cons]
    exact ih (op acc x)

theorem foldl_monoid_shift {M : Type} (op : M -> M -> M) (e : M)
    (h_left_id : forall x, op e x = x)
    (h_right_id : forall x, op x e = x)
    (h_assoc : forall a b c, op (op a b) c = op a (op b c))
    (acc : M) (xs : List M) :
    List.foldl op acc xs = op acc (List.foldl op e xs) := by
  induction xs generalizing acc with
  | nil =>
    simp only [List.foldl_nil]
    exact (h_right_id acc).symm
  | cons x xs ih =>
    simp only [List.foldl_cons, h_left_id]
    rw [ih (op acc x), ih x, h_assoc]

theorem evalChunkLoop_eq {In M Out : Type} (F : PhiFunctor0D In M Out)
    (w chunks : Nat) (acc : M) (xs : List In) :
    evalChunkLoop F w chunks acc xs = List.foldl F.op acc (xs.map F.map0d) := by
  induction chunks generalizing acc xs with
  | zero => rfl
  | succ m ih =>
    unfold evalChunkLoop
    rw [ih]
    rw [<- foldl_monoid_shift F.op F.e F.op_left_id F.op_right_id F.op_assoc
      acc ((xs.take w).map F.map0d)]
    rw [<- foldl_append_eq F.op acc ((xs.take w).map F.map0d) ((xs.drop w).map F.map0d)]
    rw [<- List.map_append, List.take_append_drop]

/-- MASTER THEOREM 1 (`master_phi_0d_chunk_subspace`):
    For ANY `PhiFunctor0D In M Out`, ANY positive chunk width `w > 0`, and ANY
    input list `xs : List In`, chunked/strip-mined evaluation equals sequential
    evaluation bit-for-bit. -/
theorem master_phi_0d_chunk_subspace {In M Out : Type}
    (F : PhiFunctor0D In M Out) (w : Nat) (hw : 0 < w) (xs : List In) :
    evalChunk F w xs = evalSeq F xs := by
  have hw0 : w != 0 := by
    apply bne_iff_ne.mpr
    omega
  have hne : Not (w = 0) := by omega
  unfold evalChunk evalSeq
  simp only [hne, reduceIte]
  rw [evalChunkLoop_eq F w (xs.length / w) F.e xs]

theorem evalChunk_eq_evalSeq_all {In M Out : Type}
    (F : PhiFunctor0D In M Out) (w : Nat) (xs : List In) :
    evalChunk F w xs = evalSeq F xs := by
  by_cases hw : w = 0
  . unfold evalChunk
    simp [hw]
  . exact master_phi_0d_chunk_subspace F w (Nat.pos_of_ne_zero hw) xs

theorem scalarBaselineCost_ge_c0d (vc : DispatchCost) (n : Nat) :
    vc.c0d_scalar <= scalarBaselineCost vc n := by
  unfold scalarBaselineCost
  by_cases hn : n = 0
  . simp [hn]
  . simp only [hn, reduceIte]
    have hpos : 1 <= n := Nat.pos_of_ne_zero hn
    calc
      vc.c0d_scalar = 1 * vc.c0d_scalar := (Nat.one_mul vc.c0d_scalar).symm
      _ <= n * vc.c0d_scalar := Nat.mul_le_mul_right vc.c0d_scalar hpos

theorem dispatchAdmissible_unpack (vc : DispatchCost) (w : Nat)
    (hadm : dispatchAdmissible vc w = true) :
    0 < w /\
    99 * (vc.c0d_scalar + vc.c_guard_tax) <= 100 * vc.c0d_scalar /\
    vc.c_vec_step + vc.c_guard_tax <= w * vc.c0d_scalar := by
  unfold dispatchAdmissible at hadm
  have h12 : (decide (0 < w) && decide (99 * (vc.c0d_scalar + vc.c_guard_tax) <= 100 * vc.c0d_scalar)) = true :=
    (Bool.and_eq_true _ _ |>.mp hadm).1
  have h3 : decide (vc.c_vec_step + vc.c_guard_tax <= w * vc.c0d_scalar) = true :=
    (Bool.and_eq_true _ _ |>.mp hadm).2
  have h1 : decide (0 < w) = true := (Bool.and_eq_true _ _ |>.mp h12).1
  have h2 : decide (99 * (vc.c0d_scalar + vc.c_guard_tax) <= 100 * vc.c0d_scalar) = true :=
    (Bool.and_eq_true _ _ |>.mp h12).2
  exact And.intro (decide_eq_true_iff.mp h1)
    (And.intro (decide_eq_true_iff.mp h2) (decide_eq_true_iff.mp h3))

theorem unified_1d_dominance (vc : DispatchCost) (w n : Nat)
    (hadm : dispatchAdmissible vc w = true) (hle : w <= n) :
    unifiedDispatchCost vc w n <= scalarBaselineCost vc n := by
  have h := dispatchAdmissible_unpack vc w hadm
  have hw_pos := h.1
  have hvec := h.2.2
  have hw0 : Not (w = 0) := by omega
  have hnotlt : Not (n < w) := by omega
  have hn0 : Not (n = 0) := by omega
  unfold unifiedDispatchCost scalarBaselineCost
  simp only [hw0, hnotlt, hn0, reduceIte]
  have hq_pos : 1 <= n / w := (Nat.le_div_iff_mul_le hw_pos).mpr (by simpa [Nat.one_mul] using hle)
  have hdiv : (n / w) * w + n % w = n := by
    rw [Nat.mul_comm]
    exact Nat.div_add_mod n w
  have hstep1 : vc.c_guard_tax + (n / w) * vc.c_vec_step <= (n / w) * (w * vc.c0d_scalar) := by
    have hq_split : n / w = (n / w - 1) + 1 := (Nat.sub_add_cancel hq_pos).symm
    rw [hq_split, Nat.add_mul, Nat.one_mul, Nat.add_mul, Nat.one_mul]
    have hprev : (n / w - 1) * vc.c_vec_step <= (n / w - 1) * (w * vc.c0d_scalar) :=
      Nat.mul_le_mul_left (n / w - 1) (Nat.le_trans (Nat.le_add_right _ _) hvec)
    omega
  have hbase : n * vc.c0d_scalar = (n / w) * (w * vc.c0d_scalar) + (n % w) * vc.c0d_scalar := by
    calc
      n * vc.c0d_scalar = ((n / w) * w + n % w) * vc.c0d_scalar := by rw [hdiv]
      _ = ((n / w) * w) * vc.c0d_scalar + (n % w) * vc.c0d_scalar := Nat.add_mul _ _ _
      _ = (n / w) * (w * vc.c0d_scalar) + (n % w) * vc.c0d_scalar := by rw [Nat.mul_assoc]
  rw [hbase]
  omega

/-- MASTER THEOREM 2 (`master_phi_0d_vacuum_dominance`):
    When `dispatchAdmissible vc w = true`, the unified `0D -> 1D` functor dispatch:
    1) preserves exact sequential semantics for all `xs : List In`,
    2) guarantees `>= 0.99x` cost dominance across ALL `n : Nat` (including the
       `0D` vacuum boundary `n = 0`, `n = 1`, and `n < w`),
    3) achieves strict `<= 1.00x` cost dominance on all `1D` lengths `w <= n`. -/
theorem master_phi_0d_vacuum_dominance {In M Out : Type}
    (F : PhiFunctor0D In M Out) (vc : DispatchCost) (w : Nat)
    (hadm : dispatchAdmissible vc w = true) :
    (forall xs : List In, evalChunk F w xs = evalSeq F xs) /\
    (forall n : Nat, 99 * unifiedDispatchCost vc w n <= 100 * scalarBaselineCost vc n) /\
    (forall n : Nat, w <= n -> unifiedDispatchCost vc w n <= scalarBaselineCost vc n) := by
  have h := dispatchAdmissible_unpack vc w hadm
  have hw_pos := h.1
  have h0d := h.2.1
  refine And.intro (fun xs => master_phi_0d_chunk_subspace F w hw_pos xs) (And.intro ?_ ?_)
  . intro n
    by_cases hlt : n < w
    . have hw0 : Not (w = 0) := by omega
      unfold unifiedDispatchCost
      simp only [hw0, hlt, reduceIte]
      have hfloor := scalarBaselineCost_ge_c0d vc n
      omega
    . have h1d := unified_1d_dominance vc w n hadm (Nat.le_of_not_lt hlt)
      omega
  . intro n hle
    exact unified_1d_dominance vc w n hadm hle

-- ============================================================================
-- 4. Six Prior Proof Subspace Coverages
-- ============================================================================

def monoidPhi {A : Type} (op : A -> A -> A) (e : A)
    (h_left_id : forall x, op e x = x)
    (h_right_id : forall x, op x e = x)
    (h_assoc : forall a b c, op (op a b) c = op a (op b c)) :
    PhiFunctor0D A A A where
  map0d := id
  op := op
  e := e
  proj := id
  op_assoc := h_assoc
  op_left_id := h_left_id
  op_right_id := h_right_id

/-- Subspace Coverage 1 (covers `ZeroAxioms.assoc_monoid_chunk_fold_eq`):
    Any associative monoid `(A, op, e)` embeds directly into `PhiFunctor0D`
    with `evalChunk = List.foldl op e xs` for all `w > 0` and all `xs`. -/
theorem subspace_assoc_monoid_chunk_fold {A : Type}
    (op : A -> A -> A) (e : A)
    (h_left_id : forall x, op e x = x)
    (h_right_id : forall x, op x e = x)
    (h_assoc : forall a b c, op (op a b) c = op a (op b c))
    (w : Nat) (hw : 0 < w) (xs : List A) :
    evalChunk (monoidPhi op e h_left_id h_right_id h_assoc) w xs = List.foldl op e xs := by
  rw [master_phi_0d_chunk_subspace _ w hw xs]
  simp [evalSeq, monoidPhi]

theorem bv8_or_assoc (a b c : BitVec 8) : (a ||| b) ||| c = a ||| (b ||| c) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i _hi
  simp [Bool.or_assoc]

theorem bv8_zero_or (x : BitVec 8) : 0#8 ||| x = x := by
  apply BitVec.eq_of_getLsbD_eq
  intro i _hi
  simp

theorem bv8_or_zero (x : BitVec 8) : x ||| 0#8 = x := by
  apply BitVec.eq_of_getLsbD_eq
  intro i _hi
  simp

theorem bv8_or_and_distrib (a b m : BitVec 8) :
    (a ||| b) &&& m = (a &&& m) ||| (b &&& m) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i _hi
  simp [Bool.and_or_distrib_right]

theorem bv8_or_eq_zero_iff (a b : BitVec 8) :
    a ||| b = 0#8 <-> a = 0#8 /\ b = 0#8 := by
  constructor
  . intro h
    constructor <;> apply BitVec.eq_of_getLsbD_eq <;> intro i _hi
    . have hi := congrArg (fun v => v.getLsbD i) h; simp at hi; simp [hi.1]
    . have hi := congrArg (fun v => v.getLsbD i) h; simp at hi; simp [hi.2]
  . intro hab; rw [hab.1, hab.2]; rfl

def asciiOrPhi : PhiFunctor0D (BitVec 8) (BitVec 8) Bool where
  map0d := id
  op := (. ||| .)
  e := 0#8
  proj := fun acc => (acc &&& 0x80#8) == 0#8
  op_assoc := bv8_or_assoc
  op_left_id := bv8_zero_or
  op_right_id := bv8_or_zero

theorem ascii_or_fold_aux (acc : BitVec 8) (bs : List (BitVec 8)) :
    (List.foldl (. ||| .) acc bs) &&& 0x80#8 = 0#8 <->
      (acc &&& 0x80#8 = 0#8 /\ forall b, Membership.mem bs b -> b &&& 0x80#8 = 0#8) := by
  induction bs generalizing acc with
  | nil => simp
  | cons b rest ih =>
    simp only [List.foldl_cons, List.mem_cons, forall_eq_or_imp]
    rw [ih (acc ||| b), bv8_or_and_distrib, bv8_or_eq_zero_iff, and_assoc]

/-- Subspace Coverage 2 (covers `ZeroAxioms.branchless_ascii_or_sound`):
    `BitVec 8` bitwise-OR monoid with `0x80` mask projection is a `PhiFunctor0D`
    instance whose `evalChunk` agrees with `all bytes < 0x80` for all `w > 0`. -/
theorem subspace_branchless_ascii_or (w : Nat) (hw : 0 < w) (bs : List (BitVec 8)) :
    evalChunk asciiOrPhi w bs = evalSeq asciiOrPhi bs /\
    (evalChunk asciiOrPhi w bs = true <->
      forall b, Membership.mem bs b -> b &&& 0x80#8 = 0#8) := by
  have heq := master_phi_0d_chunk_subspace asciiOrPhi w hw bs
  refine And.intro heq ?_
  rw [heq]
  simp only [evalSeq, asciiOrPhi, List.map_id, beq_iff_eq]
  rw [ascii_or_fold_aux 0#8 bs]
  simp

def unrollFrom {A : Type} (start count : Nat) (step : Nat -> A -> A) (acc : A) : A :=
  match count with
  | 0 => acc
  | n + 1 => unrollFrom (start + 1) n step (step start acc)

def natRangeFrom : Nat -> Nat -> List Nat
  | _, 0 => []
  | start, n + 1 => start :: natRangeFrom (start + 1) n

def endoPhi {A : Type} (step : Nat -> A -> A) (init : A) :
    PhiFunctor0D Nat (A -> A) A where
  map0d := step
  op := fun f g => fun a => g (f a)
  e := fun a => a
  proj := fun f => f init
  op_assoc := fun _ _ _ => rfl
  op_left_id := fun _ => rfl
  op_right_id := fun _ => rfl

theorem endo_foldl_eq_unroll {A : Type} (step : Nat -> A -> A)
    (start count : Nat) (f : A -> A) (init : A) :
    (List.foldl (fun g h => fun a => h (g a)) f ((natRangeFrom start count).map step)) init =
      unrollFrom start count step (f init) := by
  induction count generalizing start f with
  | zero => rfl
  | succ m ih =>
    simp only [natRangeFrom, List.map_cons, List.foldl_cons, unrollFrom]
    exact ih (start + 1) (fun a => step start (f a))

/-- Subspace Coverage 3 (covers `ZeroAxioms.strip_mine_theta_sound`):
    Counted `Theta` loops embed via the Cayley endomorphism monoid `(A -> A)`
    into `PhiFunctor0D`, making `evalChunk` equal `unrollFrom 0 n step init`. -/
theorem subspace_strip_mine_theta {A : Type} (n k : Nat) (hk : 0 < k)
    (step : Nat -> A -> A) (init : A) :
    evalChunk (endoPhi step init) k (natRangeFrom 0 n) = unrollFrom 0 n step init := by
  rw [master_phi_0d_chunk_subspace _ k hk (natRangeFrom 0 n)]
  unfold evalSeq endoPhi
  exact endo_foldl_eq_unroll step 0 n (fun a => a) init

def firstHitOp {R : Type} (a b : Option R) : Option R :=
  match a with
  | some r => some r
  | none => b

def firstHitPhi {In R : Type} (pred : In -> Option R) :
    PhiFunctor0D In (Option R) (Option R) where
  map0d := pred
  op := firstHitOp
  e := none
  proj := id
  op_assoc := fun a b c => by cases a <;> rfl
  op_left_id := fun _ => rfl
  op_right_id := fun a => by cases a <;> rfl

/-- Subspace Coverage 4 (covers `ByteClassPred`, `NibbleLut`, `TwoBufMismatch`,
    and `WriteOnceLatch` via the First-Hit Monoid `(Option R, firstHitOp, none)`):
    Chunked evaluation equals sequential first-hit scan for all `w > 0`. -/
theorem subspace_first_hit_early_exit {In R : Type}
    (pred : In -> Option R) (w : Nat) (hw : 0 < w) (xs : List In) :
    evalChunk (firstHitPhi pred) w xs = evalSeq (firstHitPhi pred) xs :=
  master_phi_0d_chunk_subspace (firstHitPhi pred) w hw xs

def byteClassPredPhi (pred : UInt8 -> Bool) :
    PhiFunctor0D (Prod Nat UInt8) (Option Nat) (Option Nat) :=
  firstHitPhi (fun p => if pred p.2 then some p.1 else none)

def nibbleLutPhi (loLut hiLut : UInt8 -> UInt8) (hitOnNonzero : Bool) :
    PhiFunctor0D (Prod Nat UInt8) (Option Nat) (Option Nat) :=
  firstHitPhi (fun p =>
    let hit := ((loLut (p.2 &&& 0x0F)) &&& (hiLut (p.2 >>> 4))) != 0
    if hit == hitOnNonzero then some p.1 else none)

def twoBufMismatchPhi :
    PhiFunctor0D (Prod Nat (Prod UInt8 UInt8)) (Option Nat) (Option Nat) :=
  firstHitPhi (fun p => if p.2.1 != p.2.2 then some p.1 else none)

def writeOnceLatchPhi {R : Type} :
    PhiFunctor0D (Option R) (Option R) (Option R) :=
  firstHitPhi id

theorem subspace_first_hit_family_covered {R : Type} (w : Nat) (hw : 0 < w)
    (bytePred : UInt8 -> Bool) (loLut hiLut : UInt8 -> UInt8) (hitOnNonzero : Bool)
    (bs : List (Prod Nat UInt8)) (pairs : List (Prod Nat (Prod UInt8 UInt8)))
    (latches : List (Option R)) :
    evalChunk (byteClassPredPhi bytePred) w bs = evalSeq (byteClassPredPhi bytePred) bs /\
    evalChunk (nibbleLutPhi loLut hiLut hitOnNonzero) w bs =
      evalSeq (nibbleLutPhi loLut hiLut hitOnNonzero) bs /\
    evalChunk twoBufMismatchPhi w pairs = evalSeq twoBufMismatchPhi pairs /\
    evalChunk (@writeOnceLatchPhi R) w latches = evalSeq (@writeOnceLatchPhi R) latches :=
  And.intro (subspace_first_hit_early_exit _ w hw bs)
    (And.intro (subspace_first_hit_early_exit _ w hw bs)
      (And.intro (subspace_first_hit_early_exit _ w hw pairs)
        (subspace_first_hit_early_exit _ w hw latches)))

def argMaxOp (a b : Option (Prod Int Nat)) : Option (Prod Int Nat) :=
  match a, b with
  | none, b => b
  | a, none => a
  | some p, some q => if p.1 < q.1 then some q else some p

theorem argMaxOp_assoc (a b c : Option (Prod Int Nat)) :
    argMaxOp (argMaxOp a b) c = argMaxOp a (argMaxOp b c) := by
  cases a with
  | none => rfl
  | some p =>
    cases b with
    | none => simp [argMaxOp]
    | some q =>
      cases c with
      | none => by_cases hpq : p.1 < q.1 <;> simp [argMaxOp, hpq]
      | some r =>
        unfold argMaxOp
        by_cases hpq : p.1 < q.1 <;> by_cases hqr : q.1 < r.1 <;>
          by_cases hpr : p.1 < r.1 <;> simp [hpq, hqr, hpr] <;> omega

def argMaxPhi : PhiFunctor0D (Prod Int Nat) (Option (Prod Int Nat)) (Option (Prod Int Nat)) where
  map0d := some
  op := argMaxOp
  e := none
  proj := id
  op_assoc := argMaxOp_assoc
  op_left_id := fun _ => rfl
  op_right_id := fun a => by cases a <;> rfl

def argMinOp (a b : Option (Prod Int Nat)) : Option (Prod Int Nat) :=
  match a, b with
  | none, b => b
  | a, none => a
  | some p, some q => if q.1 < p.1 then some q else some p

theorem argMinOp_assoc (a b c : Option (Prod Int Nat)) :
    argMinOp (argMinOp a b) c = argMinOp a (argMinOp b c) := by
  cases a with
  | none => rfl
  | some p =>
    cases b with
    | none => simp [argMinOp]
    | some q =>
      cases c with
      | none => by_cases hqp : q.1 < p.1 <;> simp [argMinOp, hqp]
      | some r =>
        unfold argMinOp
        by_cases hqp : q.1 < p.1 <;> by_cases hrq : r.1 < q.1 <;>
          by_cases hrp : r.1 < p.1 <;> simp [hqp, hrq, hrp] <;> omega

def argMinPhi : PhiFunctor0D (Prod Int Nat) (Option (Prod Int Nat)) (Option (Prod Int Nat)) where
  map0d := some
  op := argMinOp
  e := none
  proj := id
  op_assoc := argMinOp_assoc
  op_left_id := fun _ => rfl
  op_right_id := fun a => by cases a <;> rfl

/-- Subspace Coverage 5 (covers `ArgMax` / `ArgMin` first-tie-breaking scan):
    Associative better-of monoid `Option (Int x Nat)` yields identical `evalChunk`
    and `evalSeq` for all chunk widths `w > 0` and all indexed value lists. -/
theorem subspace_argmax_scan (w : Nat) (hw : 0 < w) (xs : List (Prod Int Nat)) :
    evalChunk argMaxPhi w xs = evalSeq argMaxPhi xs /\
    evalChunk argMinPhi w xs = evalSeq argMinPhi xs :=
  And.intro (master_phi_0d_chunk_subspace argMaxPhi w hw xs)
    (master_phi_0d_chunk_subspace argMinPhi w hw xs)

/-- Subspace Coverage 6 (covers `ZeroAxioms.phi_semantic_and_cost_dominance`):
    For ANY `PhiFunctor0D`, `DispatchCost`, and width `w`, fail-closed `evalGated`
    always matches `evalSeq` and never regresses below `0.99x` scalar cost. -/
theorem subspace_phi_semantic_and_cost_dominance {In M Out : Type}
    (F : PhiFunctor0D In M Out) (vc : DispatchCost) (w : Nat) :
    (forall xs : List In, evalGated F vc w xs = evalSeq F xs) /\
    (forall n : Nat, 99 * gatedCost vc w n <= 100 * scalarBaselineCost vc n) := by
  constructor
  . intro xs
    unfold evalGated
    cases hadm : dispatchAdmissible vc w
    . simp
    . exact (master_phi_0d_vacuum_dominance F vc w hadm).1 xs
  . intro n
    unfold gatedCost
    cases hadm : dispatchAdmissible vc w
    . simp; omega
    . exact (master_phi_0d_vacuum_dominance F vc w hadm).2.1 n

-- ============================================================================
-- 5. Four NEW Strictly Harder Qdrant Vector Kernel Subspace Coverages
-- ============================================================================

def bv32AddPhi {In : Type} (f : In -> BitVec 32) :
    PhiFunctor0D In (BitVec 32) (BitVec 32) where
  map0d := f
  op := (. + .)
  e := 0#32
  proj := id
  op_assoc := BitVec.add_assoc
  op_left_id := BitVec.zero_add
  op_right_id := BitVec.add_zero

def qdrantDotIntPhi : PhiFunctor0D (Prod UInt8 UInt8) (BitVec 32) (BitVec 32) :=
  bv32AddPhi (fun p => BitVec.setWidth 32 p.1.toBitVec * BitVec.setWidth 32 p.2.toBitVec)

/-- Subspace Coverage 7 (NEW Qdrant `dot_similarity_bytes` `(u8 x u8) -> i32`):
    Exact widening multiply-add sum over `BitVec 32` is invariant across all
    chunk widths `w > 0`. -/
theorem subspace_qdrant_dot_int (w : Nat) (hw : 0 < w)
    (pairs : List (Prod UInt8 UInt8)) :
    evalChunk qdrantDotIntPhi w pairs = evalSeq qdrantDotIntPhi pairs :=
  master_phi_0d_chunk_subspace qdrantDotIntPhi w hw pairs

def bv64PopcntAux (x : BitVec 64) : Nat -> Nat
  | 0 => 0
  | i + 1 => bv64PopcntAux x i + (if x.getLsbD i then 1 else 0)

def bv64Popcnt (x : BitVec 64) : Nat :=
  bv64PopcntAux x 64

def qdrantXorPopcntPhi : PhiFunctor0D (Prod (BitVec 64) (BitVec 64)) Nat Nat where
  map0d := fun p => bv64Popcnt (p.1 ^^^ p.2)
  op := Nat.add
  e := 0
  proj := id
  op_assoc := Nat.add_assoc
  op_left_id := Nat.zero_add
  op_right_id := Nat.add_zero

/-- Subspace Coverage 8 (NEW Qdrant `xor_popcnt` binary quantization Hamming):
    Exact `popcnt(a ^^^ b)` accumulation over `Nat` (and isomorphic `usize`) is
    invariant across all chunk widths `w > 0`. -/
theorem subspace_qdrant_xor_popcnt (w : Nat) (hw : 0 < w)
    (words : List (Prod (BitVec 64) (BitVec 64))) :
    evalChunk qdrantXorPopcntPhi w words = evalSeq qdrantXorPopcntPhi words :=
  master_phi_0d_chunk_subspace qdrantXorPopcntPhi w hw words

def qdrantL2IntPhi : PhiFunctor0D (Prod UInt8 UInt8) (BitVec 32) (BitVec 32) :=
  bv32AddPhi (fun p =>
    let d := BitVec.setWidth 32 p.1.toBitVec - BitVec.setWidth 32 p.2.toBitVec
    d * d)

/-- Subspace Coverage 9 (NEW Qdrant `euclid_similarity_bytes` `(u8 x u8) -> i32`):
    Exact `(a - b)^2` squared difference sum over `BitVec 32` is invariant across
    all chunk widths `w > 0`. -/
theorem subspace_qdrant_l2_int (w : Nat) (hw : 0 < w)
    (pairs : List (Prod UInt8 UInt8)) :
    evalChunk qdrantL2IntPhi w pairs = evalSeq qdrantL2IntPhi pairs :=
  master_phi_0d_chunk_subspace qdrantL2IntPhi w hw pairs

def qdrantNormLhsPhi : PhiFunctor0D (Prod UInt8 UInt8) (BitVec 32) (BitVec 32) :=
  bv32AddPhi (fun p =>
    let a := BitVec.setWidth 32 p.1.toBitVec
    a * a)

def qdrantNormRhsPhi : PhiFunctor0D (Prod UInt8 UInt8) (BitVec 32) (BitVec 32) :=
  bv32AddPhi (fun p =>
    let b := BitVec.setWidth 32 p.2.toBitVec
    b * b)

theorem prodPhi3_foldl_eq {In M1 M2 M3 : Type}
    (F1 : PhiFunctor0D In M1 M1)
    (F2 : PhiFunctor0D In M2 M2)
    (F3 : PhiFunctor0D In M3 M3)
    (a1 : M1) (a2 : M2) (a3 : M3) (xs : List In) :
    List.foldl (prodPhi3 F1 F2 F3 (fun x y z => (x, (y, z)))).op (a1, (a2, a3))
      (xs.map (prodPhi3 F1 F2 F3 (fun x y z => (x, (y, z)))).map0d) =
    (List.foldl F1.op a1 (xs.map F1.map0d),
      (List.foldl F2.op a2 (xs.map F2.map0d),
       List.foldl F3.op a3 (xs.map F3.map0d))) := by
  induction xs generalizing a1 a2 a3 with
  | nil => rfl
  | cons x rest ih =>
    simp only [List.map_cons, List.foldl_cons, prodPhi3]
    exact ih (F1.op a1 (F1.map0d x)) (F2.op a2 (F2.map0d x)) (F3.op a3 (F3.map0d x))

/-- Subspace Coverage 10 (NEW Qdrant `cosine_similarity_bytes` 3-accumulator
    Product Monoid `(dot, norm1, norm2)` over `BitVec 32 x BitVec 32 x BitVec 32`):
    Single-pass fused `evalProduct` equals both sequential evaluation AND the
    triple of independent `dot`, `norm1`, and `norm2` reductions for all `w > 0`. -/
theorem subspace_qdrant_cosine_product3 (w : Nat) (hw : 0 < w)
    (pairs : List (Prod UInt8 UInt8)) :
    evalProduct qdrantDotIntPhi qdrantNormLhsPhi qdrantNormRhsPhi
      (fun d n1 n2 => (d, (n1, n2))) w pairs =
    (evalSeq qdrantDotIntPhi pairs,
      (evalSeq qdrantNormLhsPhi pairs, evalSeq qdrantNormRhsPhi pairs)) := by
  unfold evalProduct
  rw [master_phi_0d_chunk_subspace _ w hw pairs]
  unfold evalSeq
  exact prodPhi3_foldl_eq qdrantDotIntPhi qdrantNormLhsPhi qdrantNormRhsPhi
    qdrantDotIntPhi.e qdrantNormLhsPhi.e qdrantNormRhsPhi.e pairs

-- ============================================================================
-- 6. Mandatory Negative-Knockout Theorems (Non-Degeneracy)
-- ============================================================================

/-- Negative Knockout 1 (`knockout_non_assoc_sub`):
    `Int.sub` violates `op_assoc` on `(1 - 1) - 1 != 1 - (1 - 1)`, proving
    `PhiFunctor0D` rejects non-associative reductions. -/
theorem knockout_non_assoc_sub :
    Not (Int.sub (Int.sub 1 1) 1 = Int.sub 1 (Int.sub 1 1)) /\
    Not (Exists (fun F : PhiFunctor0D Int Int Int => F.op = Int.sub)) := by
  constructor
  . decide
  . intro hex
    cases hex with
    | intro F hF =>
      have hassoc := F.op_assoc 1 1 1
      rw [hF] at hassoc
      have hbad : Not (Int.sub (Int.sub 1 1) 1 = Int.sub 1 (Int.sub 1 1)) := by decide
      exact hbad hassoc

/-- Negative Knockout 2 (`knockout_inadmissible_0d_vacuum`):
    When `c_guard_tax` violates the `0D` boundary tolerance at `len = 1`
    (e.g. `c0d_scalar = 100`, `c_guard_tax = 5`), `dispatchAdmissible` returns
    `false`, proving the `0D` gate refuses sub-0.99x trivial leaf wrapping. -/
theorem knockout_inadmissible_0d_vacuum :
    let vc : DispatchCost := { c0d_scalar := 100, c_guard_tax := 5, c_vec_step := 200 }
    dispatchAdmissible vc 32 = false /\
    100 * scalarBaselineCost vc 1 < 99 * unifiedDispatchCost vc 32 1 := by
  decide

-- ============================================================================
-- 7. Short-Slice Break-Even Cutoff & Zero-Frame Sibcall Laws
-- ============================================================================

/-- Scalar per-element step cost alias matching `DispatchCost` field naming. -/
def DispatchCost.cScalarStep (vc : DispatchCost) : Nat := vc.c0d_scalar

/-- One `vecW`-wide SIMD iteration cost alias matching `DispatchCost` field naming. -/
def DispatchCost.cVecStep (vc : DispatchCost) : Nat := vc.c_vec_step

/-- Exact SQ-space break-even cutoff in elements:
    Takes explicit `cCall : Nat` (taken cold-FFI + epilogue cost, decoupled from
    `vc.c_guard_tax` which is the 0D short-path not-taken branch tax).
    When per-`vecW` savings `delta := vc.cScalarStep * vecW - vc.cVecStep > 0`,
    returns `max(unroll * vecW, ceil((cCall * vecW) / delta))` using exact
    Nat ceiling division `((cCall * vecW) + delta - 1) / delta`.
    Returns `0` sentinel when `delta = 0` (non-positive SIMD savings). -/
def hybridCutoffElems (vc : DispatchCost) (cCall unroll vecW : Nat) : Nat :=
  if vc.cScalarStep * vecW > vc.cVecStep then
    let delta := vc.cScalarStep * vecW - vc.cVecStep
    let ceilBreakEven := ((cCall * vecW) + delta - 1) / delta
    Nat.max (unroll * vecW) ceilBreakEven
  else
    0

/-- Positive Soundness (`hybrid_cutoff_breakeven_sound`):
    For any `n >= hybridCutoffElems vc cCall unroll vecW` (with positive per-vector
    savings `vc.cVecStep < vc.cScalarStep * vecW`, `unroll >= 1`, `vecW >= 1`):
    (a) `n >= unroll * vecW` (at least one full unrolled SIMD iteration, never
        entering FFI only for a scalar tail like Qdrant `f32` `d = 8`), and
    (b) `n * vc.cVecStep + cCall * vecW <= n * (vc.cScalarStep * vecW)`
        (vectorized FFI path strictly beats or equals scalar baseline cost). -/
theorem hybrid_cutoff_breakeven_sound (vc : DispatchCost) (cCall unroll vecW n : Nat)
    (hsave : vc.cVecStep < vc.cScalarStep * vecW)
    (hunroll : 1 <= unroll) (hvecW : 1 <= vecW)
    (hn : hybridCutoffElems vc cCall unroll vecW <= n) :
    unroll * vecW <= n /\
    n * vc.cVecStep + cCall * vecW <= n * (vc.cScalarStep * vecW) := by
  have _ : 1 <= unroll := hunroll
  have _ : 1 <= vecW := hvecW
  have hgt : vc.cScalarStep * vecW > vc.cVecStep := hsave
  unfold hybridCutoffElems at hn
  simp only [hgt, reduceIte] at hn
  have hmax := Nat.max_le.mp hn
  refine And.intro hmax.1 ?_
  let delta := vc.cScalarStep * vecW - vc.cVecStep
  have hdelta_pos : 0 < delta := Nat.sub_pos_of_lt hsave
  let num := (cCall * vecW) + delta - 1
  have hdiv : delta * (num / delta) + num % delta = num := Nat.div_add_mod num delta
  have hmod : num % delta < delta := Nat.mod_lt num hdelta_pos
  have hmul : delta * (num / delta) <= delta * n := Nat.mul_le_mul_left delta hmax.2
  have hcall_le : cCall * vecW <= n * delta := by
    have hcomm : delta * n = n * delta := Nat.mul_comm delta n
    have hnum_eq : cCall * vecW + delta = num + 1 := by
      dsimp only [num]
      omega
    omega
  have hsplit : n * (vc.cScalarStep * vecW) = n * vc.cVecStep + n * delta := by
    have hadd : vc.cVecStep + delta = vc.cScalarStep * vecW := Nat.add_sub_of_le (Nat.le_of_lt hsave)
    calc
      n * (vc.cScalarStep * vecW) = n * (vc.cVecStep + delta) := by rw [hadd]
      _ = n * vc.cVecStep + n * delta := Nat.mul_add n vc.cVecStep delta
  rw [hsplit]
  exact Nat.add_le_add_left hcall_le (n * vc.cVecStep)

/-- Negative Knockout 3 (`hybrid_cutoff_below_fails_breakeven`):
    Exhibits both short-slice failure modes when `n = vecW < hybridCutoffElems`
    while keeping `vc.c_guard_tax = 1` (not-taken 0D branch tax) distinct from `cCall`:
    1) Qdrant `f32` `d = 8` (`unroll = 4`, `vecW = 8`, `cCall = 200`): `8 < 32 = hybridCutoffElems`,
       violating `n >= unroll * vecW` (would enter FFI only for a scalar tail);
    2) Widening `u8 -> i32` `d = 32` (`unroll = 1`, `vecW = 32`, `cCall = 4000`):
       `32 < 36 = hybridCutoffElems`, strictly violating the vectorized cost bound
       `n * cVecStep + cCall * vecW <= n * (cScalarStep * vecW)`. -/
theorem hybrid_cutoff_below_fails_breakeven :
    let vc_f32 : DispatchCost := { c0d_scalar := 120, c_guard_tax := 1, c_vec_step := 240 }
    let vc_u8 : DispatchCost := { c0d_scalar := 120, c_guard_tax := 1, c_vec_step := 240 }
    (8 < hybridCutoffElems vc_f32 200 4 8 /\ Not (4 * 8 <= 8)) /\
    (32 < hybridCutoffElems vc_u8 4000 1 32 /\
      32 * (vc_u8.cScalarStep * 32) < 32 * vc_u8.cVecStep + 4000 * 32) := by
  decide

/-- Monotonicity (`hybrid_cutoff_monotone_call_and_unroll`):
    Increasing `cCall` or `unroll` (with fixed per-element scalar and vector
    step costs) never decreases `hybridCutoffElems`. -/
theorem hybrid_cutoff_monotone_call_and_unroll
    (vc1 vc2 : DispatchCost) (cCall1 cCall2 unroll1 unroll2 vecW : Nat)
    (hscalar : vc1.cScalarStep = vc2.cScalarStep)
    (hvec : vc1.cVecStep = vc2.cVecStep)
    (hcall : cCall1 <= cCall2)
    (hunroll : unroll1 <= unroll2) :
    hybridCutoffElems vc1 cCall1 unroll1 vecW <= hybridCutoffElems vc2 cCall2 unroll2 vecW := by
  unfold hybridCutoffElems
  rw [<- hscalar, <- hvec]
  by_cases hgt : vc1.cScalarStep * vecW > vc1.cVecStep
  . simp only [hgt, reduceIte]
    have hunroll_mul : unroll1 * vecW <= unroll2 * vecW := Nat.mul_le_mul_right vecW hunroll
    have hcall_mul : cCall1 * vecW <= cCall2 * vecW := Nat.mul_le_mul_right vecW hcall
    let delta := vc1.cScalarStep * vecW - vc1.cVecStep
    have hnum : cCall1 * vecW + delta - 1 <= cCall2 * vecW + delta - 1 := by omega
    have hdiv : (cCall1 * vecW + delta - 1) / delta <=
        (cCall2 * vecW + delta - 1) / delta := Nat.div_le_div_right hnum
    exact Nat.max_le.mpr
      (And.intro
        (Nat.le_trans hunroll_mul (Nat.le_max_left _ _))
        (Nat.le_trans hdiv (Nat.le_max_right _ _)))
  . simp only [hgt, reduceIte]
    exact Nat.le_refl 0

/-- Abstract caller-side post-call normalization state around an FFI tail target. -/
structure SibcallSite where
  liveRegsAcrossCall : Nat
  postCallOps : Nat
  deriving DecidableEq, Repr

/-- Zero-frame `jmp` sibcall predicate: requires zero caller live registers
    across the call and zero post-call normalization ops in the caller. -/
def isZeroFrameSibcall (s : SibcallSite) : Bool :=
  decide (s.liveRegsAcrossCall = 0) && decide (s.postCallOps = 0)

/-- Hoisting verified post-call normalization into the callee eliminates
    caller-side post-call live registers and post-call operations. -/
def hoistPostNorm (s : SibcallSite) (hoisted : Bool) : SibcallSite :=
  if hoisted then { liveRegsAcrossCall := 0, postCallOps := 0 } else s

/-- Zero-Frame Sibcall Composition Law (`sibcall_post_free_preserves_leaf`):
    1) When callee postcondition guarantees `ret <= len`, caller `min(ret, len) = ret`;
    2) When callee postcondition guarantees `ret in {0, 1}`, `(ret &&& 1) = ret`;
    3) Hoisting post-call normalization eliminates `>= 1` caller live registers
       down to `0`, turning a frame-allocating call into a zero-frame sibcall. -/
theorem sibcall_post_free_preserves_leaf (s : SibcallSite)
    (hlive : 1 <= s.liveRegsAcrossCall) (hops : 1 <= s.postCallOps) :
    (forall ret len : Nat, ret <= len -> Nat.min ret len = ret) /\
    (forall ret : BitVec 64, (ret = 0#64 \/ ret = 1#64) -> (ret &&& 1#64) = ret) /\
    (isZeroFrameSibcall s = false /\
      (hoistPostNorm s true).liveRegsAcrossCall = 0 /\
      isZeroFrameSibcall (hoistPostNorm s true) = true) := by
  have _ : 1 <= s.postCallOps := hops
  refine And.intro ?_ (And.intro ?_ ?_)
  . intro ret len hle
    exact Nat.min_eq_left hle
  . intro ret h01
    cases h01 with
    | inl h0 => subst h0; decide
    | inr h1 => subst h1; decide
  . refine And.intro ?_ (And.intro rfl rfl)
    unfold isZeroFrameSibcall
    have hnz : Not (s.liveRegsAcrossCall = 0) := by omega
    simp [hnz]

/-- Negative Knockout 4 (`knockout_sibcall_blocked_by_post_work`):
    If post-call normalization (`min(ret, len)` or `ret & 1`) remains unhoisted
    in the caller (`liveRegsAcrossCall = 1, postCallOps = 1`), zero-frame sibcall
    is blocked (`isZeroFrameSibcall = false` and `>= 1` live register remains). -/
theorem knockout_sibcall_blocked_by_post_work :
    let s : SibcallSite := { liveRegsAcrossCall := 1, postCallOps := 1 }
    isZeroFrameSibcall (hoistPostNorm s false) = false /\
    1 <= (hoistPostNorm s false).liveRegsAcrossCall := by
  decide

end ZeroPhiMasterSpec
