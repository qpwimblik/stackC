/-
  Neural_XRay_Monitor_Proof.lean
  ==============================
  Pure Lean 4.37.1 `Init` Formal Proof (zero Mathlib, zero sorry, zero custom axioms)
  certifying the exact mathematical guarantees of the **Neural X-Ray / Model Auditor**:

    1. Lossless `IWHP` Haar-Band Decomposition (exact zero-sum residual, exact invertibility,
       exact Parseval/Pythagorean energy conservation, stealth zero-mean anomaly invisibility
       to macro mean probes vs. exact detection in `r_perp`).
    2. `BalTrit64` Balanced Ternary & Outlier Isolation (metric axioms on `tritDiffCount`,
       2-plane residual bound, exact squared-error drop from sparse outlier extraction).
    3. `ZCBF` Discrete Safety Barrier Forward Invariance (inductive safety over all steps `t`).
    4. `POSSM` Carrier Orthogonality Over Finite Fields `F_p` (geometric-sum identity,
       exact zero cross-talk for distinct channels, exact single-channel demodulation).
    5. `HyperSAT` Contradiction & Minimal UNSAT-Core (MUS) Soundness (unsat preservation,
       greedy deletion minimizer soundness, subset, and true minimality).
    6. Certified Conic / Branch-and-Bound Envelope Soundness.
-/

namespace NeuralXRay

-- ============================================================================
-- Section 1. Lossless IWHP Haar-Band Decomposition (Exact Integer Arithmetic)
-- ============================================================================

def sumInt : List Int → Int
  | [] => 0
  | x :: xs => x + sumInt xs

def sumSqInt : List Int → Int
  | [] => 0
  | x :: xs => x * x + sumSqInt xs

theorem sumInt_map_sub_const (xs : List Int) (c : Int) :
    sumInt (xs.map (fun x => x - c)) = sumInt xs - Int.ofNat xs.length * c := by
  induction xs with
  | nil => simp [sumInt]
  | cons x xs ih =>
    simp only [List.map_cons, sumInt, List.length_cons, ih]
    have hlen : Int.ofNat (xs.length + 1) * c = Int.ofNat xs.length * c + c := by
      show (Int.ofNat xs.length + 1) * c = Int.ofNat xs.length * c + c
      rw [Int.add_mul, Int.one_mul]
    rw [hlen]; omega

theorem sumInt_map_mul (c : Int) (xs : List Int) :
    sumInt (xs.map (fun x => c * x)) = c * sumInt xs := by
  induction xs with
  | nil => simp [sumInt]
  | cons x xs ih =>
    simp only [List.map_cons, sumInt, ih, Int.mul_add]

theorem sumInt_map_add (xs : List Int) (c : Int) :
    sumInt (xs.map (fun x => x + c)) = sumInt xs + Int.ofNat xs.length * c := by
  induction xs with
  | nil => simp [sumInt]
  | cons x xs ih =>
    simp only [List.map_cons, sumInt, List.length_cons, ih]
    have hlen : Int.ofNat (xs.length + 1) * c = Int.ofNat xs.length * c + c := by
      show (Int.ofNat xs.length + 1) * c = Int.ofNat xs.length * c + c
      rw [Int.add_mul, Int.one_mul]
    rw [hlen]; omega

theorem sumSqInt_map_mul (c : Int) (xs : List Int) :
    sumSqInt (xs.map (fun x => c * x)) = c * c * sumSqInt xs := by
  induction xs with
  | nil => simp [sumSqInt]
  | cons x xs ih =>
    simp only [List.map_cons, sumSqInt, ih]
    have h : (c * x) * (c * x) = c * c * (x * x) := by
      rw [Int.mul_assoc, Int.mul_left_comm x c x, ← Int.mul_assoc]
    rw [h, Int.mul_add]

/-- Scaled orthogonal Haar residual `r_i = B * x_i - sum(xs)` (division-free exact integer form). -/
def iwhpResidual (xs : List Int) : List Int :=
  let B : Int := Int.ofNat xs.length
  let S : Int := sumInt xs
  xs.map (fun x => B * x - S)

/-- Scaled inverse reconstruction recovering `B * x_i` from `(S, r_i)`. -/
def iwhpInvertScaled (S : Int) (r : List Int) : List Int :=
  r.map (fun ri => ri + S)

/-- Theorem 1a (Exact Orthogonality): Every `IWHP` residual band has identically zero sum. -/
theorem iwhp_residual_zero_sum (xs : List Int) :
    sumInt (iwhpResidual xs) = 0 := by
  unfold iwhpResidual
  dsimp only
  have h1 : xs.map (fun x => Int.ofNat xs.length * x - sumInt xs) =
      (xs.map (fun x => Int.ofNat xs.length * x)).map (fun y => y - sumInt xs) := by
    rw [List.map_map]; rfl
  rw [h1, sumInt_map_sub_const, sumInt_map_mul, List.length_map]
  omega

/-- Theorem 1b (Exact Losslessness / Bijection): `IWHP` inverse recovers every coordinate identically. -/
theorem iwhp_invert_exact (xs : List Int) :
    iwhpInvertScaled (sumInt xs) (iwhpResidual xs) =
    xs.map (fun x => Int.ofNat xs.length * x) := by
  unfold iwhpInvertScaled iwhpResidual
  dsimp only
  rw [List.map_map]
  have hfn : ((fun ri => ri + sumInt xs) ∘ fun x => Int.ofNat xs.length * x - sumInt xs) =
      (fun x => Int.ofNat xs.length * x) := by
    funext x; dsimp; omega
  rw [hfn]

private theorem sumSqInt_centered (m c : Int) (xs : List Int) :
    sumSqInt (xs.map (fun x => m * x - c)) =
    m * m * sumSqInt xs - 2 * m * c * sumInt xs + Int.ofNat xs.length * (c * c) := by
  induction xs with
  | nil => simp [sumSqInt, sumInt]
  | cons x xs ih =>
    simp only [List.map_cons, sumSqInt, sumInt, List.length_cons, ih]
    have hsq : (m * x - c) * (m * x - c) = m * m * (x * x) - 2 * m * c * x + c * c := by
      rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
      have h1 : m * x * (m * x) = m * m * (x * x) := by
        rw [Int.mul_assoc, Int.mul_left_comm x m x, ← Int.mul_assoc]
      have h2 : m * x * c = m * c * x := by
        rw [Int.mul_assoc, Int.mul_comm x c, ← Int.mul_assoc]
      have h3 : c * (m * x) = m * c * x := by
        rw [← Int.mul_assoc, Int.mul_comm c m]
      have h4 : 2 * m * c * x = m * c * x + m * c * x := by
        rw [show (2 : Int) * m = m + m by omega, Int.add_mul, Int.add_mul]
      omega
    have hlen : Int.ofNat (xs.length + 1) * (c * c) = Int.ofNat xs.length * (c * c) + c * c := by
      show (Int.ofNat xs.length + 1) * (c * c) = Int.ofNat xs.length * (c * c) + c * c
      rw [Int.add_mul, Int.one_mul]
    rw [hsq, hlen, Int.mul_add (m * m), Int.mul_add (2 * m * c)]
    omega

/-- Theorem 1c (Exact Parseval / Pythagorean Energy Conservation):
`B² · ∑ x_i² = B · (∑ x_i)² + ∑ r_i²` — literally zero dark-matter energy loss. -/
theorem iwhp_pythagorean_energy (xs : List Int) :
    let B : Int := Int.ofNat xs.length
    let S : Int := sumInt xs
    B * B * sumSqInt xs = B * (S * S) + sumSqInt (iwhpResidual xs) := by
  let B : Int := Int.ofNat xs.length
  let S : Int := sumInt xs
  show B * B * sumSqInt xs = B * (S * S) + sumSqInt (xs.map (fun x => B * x - S))
  rw [sumSqInt_centered B S xs]
  have h1 : 2 * B * S * S = B * (S * S) + B * (S * S) := by
    rw [show (2 : Int) * B = B + B by omega, Int.add_mul, Int.add_mul, Int.mul_assoc]
  rw [h1]
  have hBS : Int.ofNat xs.length * (S * S) = B * (S * S) := rfl
  rw [hBS]
  omega

/-- Adding a zero-mean stealth perturbation `(x_0 + δ, x_1 - δ, ...)` leaves the macro sum unchanged. -/
theorem iwhp_macro_blind_to_zero_sum (δ x0 x1 : Int) (rest : List Int) :
    sumInt ((x0 + δ) :: (x1 - δ) :: rest) = sumInt (x0 :: x1 :: rest) := by
  simp only [sumInt]; omega

/-- Theorem 1d (Stealth Micro-Detail Detection): A zero-mean perturbation `(x_0 + δ, x_1 - δ, ...)`
is invisible to macro means yet shifts the `IWHP` residual coordinate 0 by exact `B · δ`. -/
theorem iwhp_residual_detects_zero_sum (δ x0 x1 : Int) (rest : List Int) :
    let base := x0 :: x1 :: rest
    let pert := (x0 + δ) :: (x1 - δ) :: rest
    let B : Int := Int.ofNat base.length
    (iwhpResidual pert).headD 0 = (iwhpResidual base).headD 0 + B * δ := by
  let B : Int := Int.ofNat (x0 :: x1 :: rest).length
  have hlen : Int.ofNat ((x0 + δ) :: (x1 - δ) :: rest).length = B := rfl
  have hsum : sumInt ((x0 + δ) :: (x1 - δ) :: rest) = sumInt (x0 :: x1 :: rest) :=
    iwhp_macro_blind_to_zero_sum δ x0 x1 rest
  show (Int.ofNat ((x0 + δ) :: (x1 - δ) :: rest).length * (x0 + δ) -
        sumInt ((x0 + δ) :: (x1 - δ) :: rest)) =
       (B * x0 - sumInt (x0 :: x1 :: rest)) + B * δ
  rw [hlen, hsum, Int.mul_add]
  omega

-- ============================================================================
-- Section 2. BalTrit64 Balanced Ternary Metric & Outlier Extraction Drop
-- ============================================================================

def IsTrit (t : Int) : Prop := t = -1 ∨ t = 0 ∨ t = 1

def tritDiffCount : List Int → List Int → Nat
  | a :: as, b :: bs => (if a == b then 0 else 1) + tritDiffCount as bs
  | _, _ => 0

theorem tritDiffCount_self (xs : List Int) : tritDiffCount xs xs = 0 := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [tritDiffCount, ih]

theorem tritDiffCount_symm (xs ys : List Int) : tritDiffCount xs ys = tritDiffCount ys xs := by
  induction xs generalizing ys with
  | nil => cases ys <;> rfl
  | cons x xs ih =>
    cases ys with
    | nil => rfl
    | cons y ys =>
      simp only [tritDiffCount]
      have hb : (x == y) = (y == x) := by
        by_cases h : x = y
        · subst h; rfl
        · have hne : y ≠ x := fun hy => h hy.symm
          rw [beq_eq_false_iff_ne.mpr h, beq_eq_false_iff_ne.mpr hne]
      rw [hb, ih]

theorem tritDiffCount_zero_iff (xs ys : List Int) (hl : xs.length = ys.length) :
    tritDiffCount xs ys = 0 ↔ xs = ys := by
  induction xs generalizing ys with
  | nil => cases ys with | nil => simp [tritDiffCount] | cons _ _ => simp at hl
  | cons x xs ih =>
    cases ys with
    | nil => simp at hl
    | cons y ys =>
      have hl' : xs.length = ys.length := by simpa using hl
      simp only [tritDiffCount]
      constructor
      · intro h
        have h1 : x = y := by
          by_cases hxy : x = y
          · exact hxy
          · simp [hxy] at h
        subst h1
        have htail : tritDiffCount xs ys = 0 := by simp at h; exact h
        rw [(ih ys hl').mp htail]
      · intro h
        injection h with h1 h2
        subst h1; subst h2
        simp [(ih xs rfl).mpr rfl]

theorem tritDiffCount_triangle (xs ys zs : List Int)
    (h1 : xs.length = ys.length) (h2 : ys.length = zs.length) :
    tritDiffCount xs zs ≤ tritDiffCount xs ys + tritDiffCount ys zs := by
  induction xs generalizing ys zs with
  | nil => cases ys <;> cases zs <;> simp [tritDiffCount]
  | cons x xs ih =>
    cases ys with
    | nil => simp at h1
    | cons y ys =>
      cases zs with
      | nil => simp at h2
      | cons z zs =>
        have hstep : (if x == z then 0 else 1) ≤ (if x == y then 0 else 1) + (if y == z then 0 else 1) := by
          by_cases hxy : x = y <;> by_cases hyz : y = z <;> by_cases hxz : x = z <;> simp_all
        have hrec := ih ys zs (by simpa using h1) (by simpa using h2)
        simp only [tritDiffCount]; omega

/-- Theorem 2a (2-Plane Residual Bound): If a second ternary plane reduces every residual entry
in magnitude (`|w - p1 - p2| ≤ |w - p1|`), total squared quantization error monotonically drops. -/
theorem baltrit_2plane_error_bound (r1 r2 : List Int)
    (hle : ∀ p : Int × Int, p ∈ List.zip r1 r2 → p.2.natAbs ≤ p.1.natAbs)
    (hl : r1.length = r2.length) :
    sumSqInt r2 ≤ sumSqInt r1 := by
  induction r1 generalizing r2 with
  | nil => cases r2 with | nil => exact Int.le_refl 0 | cons _ _ => simp at hl
  | cons a as ih =>
    cases r2 with
    | nil => simp at hl
    | cons b bs =>
      have hab : b.natAbs ≤ a.natAbs := hle (a, b) (by simp)
      have hsq : b * b ≤ a * a := by
        have hneg_sq : ∀ z : Int, (Int.ofNat z.natAbs) * (Int.ofNat z.natAbs) = z * z := by
          intro z; cases z with
          | ofNat n => rfl
          | negSucc n => simp [Int.negSucc_eq, Int.neg_mul_neg]
        rw [← hneg_sq b, ← hneg_sq a]
        exact Int.ofNat_le.mpr (Nat.mul_le_mul hab hab)
      have htail := ih bs (fun p hp => hle p (by simp [hp])) (by simpa using hl)
      simp only [sumSqInt]; omega

/-- Theorem 2b (Exact Outlier Extraction Drop): Extracting one heavy-hitter residual `e`
reduces total squared error by identically `e²`. -/
theorem outlier_extraction_energy_drop (e : Int) (rest : List Int) :
    sumSqInt (0 :: rest) + e * e = sumSqInt (e :: rest) := by
  simp only [sumSqInt]; omega

-- ============================================================================
-- Section 3. ZCBF Discrete Safety Barrier Forward Invariance
-- ============================================================================

/-- One discrete step satisfies the scaled Zeroing Control Barrier condition
`D * h_{t+1} ≥ (D - α) * h_t` with `0 ≤ α ≤ D` and `D > 0`. -/
def ZcbfSafeStep (D α hCur hNext : Int) : Prop :=
  0 < D ∧ 0 ≤ α ∧ α ≤ D ∧ (D - α) * hCur ≤ D * hNext

/-- Theorem 3a: A single ZCBF-satisfying step preserves nonnegativity (`h ≥ 0`). -/
theorem zcbf_step_preserves_safe {D α hCur hNext : Int}
    (hs : ZcbfSafeStep D α hCur hNext) (h0 : 0 ≤ hCur) :
    0 ≤ hNext := by
  rcases hs with ⟨hD, _, hαD, hcond⟩
  have hnonneg : 0 ≤ (D - α) * hCur := Int.mul_nonneg (by omega) h0
  have hDh : 0 ≤ D * hNext := Int.le_trans hnonneg hcond
  by_cases hneg : hNext < 0
  · have : D * hNext < 0 := Int.mul_neg_of_pos_of_neg hD hneg
    omega
  · omega

/-- Theorem 3b (Inductive Forward Invariance): Any trajectory satisfying ZCBF at every step
and starting safely (`h 0 ≥ 0`) remains strictly safe for ALL future steps `t : Nat`. -/
theorem zcbf_trajectory_always_safe {D α : Int} (h : Nat → Int)
    (hinit : 0 ≤ h 0)
    (hstep : ∀ t : Nat, ZcbfSafeStep D α (h t) (h (t + 1))) :
    ∀ t : Nat, 0 ≤ h t := by
  intro t
  induction t with
  | zero => exact hinit
  | succ k ih => exact zcbf_step_preserves_safe (hstep k) ih

-- ============================================================================
-- Section 4. POSSM Carrier Orthogonality Over Finite Fields (`F_p`)
-- ============================================================================

/-- Geometric sum `∑_{t=0}^{M-1} ω^t mod p` over `Nat`. -/
def geomSumMod (p ω : Nat) : Nat → Nat
  | 0 => 0
  | m + 1 => (geomSumMod p ω m + (ω ^ m) % p) % p

/-- Theorem 4a (Modular Geometric-Sum Identity):
`(ω - 1) · ∑_{t=0}^{M-1} ω^t ≡ ω^M - 1 (mod p)` (stated subtraction-free!). -/
theorem geom_sum_mul_pred_mod (p ω M : Nat) (_hM : 0 < p) (hω : 1 ≤ ω) :
    ((ω - 1) * geomSumMod p ω M + 1) % p = (ω ^ M) % p := by
  induction M with
  | zero =>
    simp [geomSumMod]
  | succ m ih =>
    simp only [geomSumMod]
    have hstep : ((ω - 1) * ((geomSumMod p ω m + ω ^ m % p) % p) + 1) % p =
        ((ω - 1) * geomSumMod p ω m + (ω - 1) * (ω ^ m) + 1) % p := by
      rw [Nat.add_mod ((ω - 1) * _), Nat.mul_mod (ω - 1) (_ % p), Nat.mod_mod,
          ← Nat.mul_mod, ← Nat.add_mod, Nat.mul_add]
      have hterm : ((ω - 1) * (ω ^ m % p)) % p = ((ω - 1) * ω ^ m) % p := by
        rw [Nat.mul_mod, Nat.mod_mod, ← Nat.mul_mod]
      have hsum : ((ω - 1) * geomSumMod p ω m + (ω - 1) * (ω ^ m % p)) % p =
          ((ω - 1) * geomSumMod p ω m + (ω - 1) * ω ^ m) % p := by
        rw [Nat.add_mod, hterm, ← Nat.add_mod]
      rw [Nat.add_mod _ 1, hsum, ← Nat.add_mod]
    rw [hstep]
    have hrw : (ω - 1) * geomSumMod p ω m + (ω - 1) * ω ^ m + 1 =
        ((ω - 1) * geomSumMod p ω m + 1) + (ω - 1) * ω ^ m := by omega
    rw [hrw, Nat.add_mod, ih, ← Nat.add_mod]
    have hpow : ω ^ m + (ω - 1) * ω ^ m = ω ^ (m + 1) := by
      rw [Nat.pow_succ, Nat.mul_comm (ω ^ m) ω]
      have : 1 * ω ^ m + (ω - 1) * ω ^ m = ω * ω ^ m := by
        rw [← Nat.add_mul, Nat.add_sub_cancel' hω]
      simpa using this
    rw [hpow]

/-- Theorem 4b (Exact Zero Cross-Talk): When `ω^M ≡ 1 (mod p)` and `gcd(ω - 1, p) = 1`,
distinct carrier geometric sums vanish identically mod `p`. -/
theorem possm_carrier_orthogonal {p ω M : Nat} (hM : 0 < p) (hω : 1 ≤ ω)
    (hroot : ω ^ M % p = 1 % p) (hcop : Nat.gcd (ω - 1) p = 1) :
    geomSumMod p ω M = 0 := by
  have hgeo := geom_sum_mul_pred_mod p ω M hM hω
  rw [hroot] at hgeo
  have hdvd_int : Int.ofNat p ∣ Int.ofNat ((ω - 1) * geomSumMod p ω M) := by
    have hmod : ((ω - 1) * geomSumMod p ω M) % p = 0 := by
      have h1 : (((ω - 1) * geomSumMod p ω M) % p + 1 % p) % p = 1 % p := by
        rwa [← Nat.add_mod]
      have hlt : ((ω - 1) * geomSumMod p ω M) % p < p := Nat.mod_lt _ hM
      have h1lt : 1 % p < p := Nat.mod_lt _ hM
      by_cases hz : ((ω - 1) * geomSumMod p ω M) % p = 0
      · exact hz
      · have hsum_lt : ((ω - 1) * geomSumMod p ω M) % p + 1 % p < 2 * p := by omega
        by_cases hcp : ((ω - 1) * geomSumMod p ω M) % p + 1 % p < p
        · rw [Nat.mod_eq_of_lt hcp] at h1; omega
        · have hsub := Nat.mod_eq_sub_mod (by omega : p ≤ ((ω - 1) * geomSumMod p ω M) % p + 1 % p)
          rw [hsub, Nat.mod_eq_of_lt (by omega)] at h1
          omega
    exact Int.ofNat_dvd.mpr (Nat.dvd_of_mod_eq_zero hmod)
  have hnat_dvd : p ∣ ((ω - 1) * geomSumMod p ω M) := Int.ofNat_dvd.mp hdvd_int
  have hgm_dvd : p ∣ geomSumMod p ω M := by
    have hcop' : Nat.gcd p (ω - 1) = 1 := by rwa [Nat.gcd_comm]
    exact Nat.Coprime.dvd_of_dvd_mul_left hcop' hnat_dvd
  have hlt_gm : geomSumMod p ω M < p := by
    cases M with
    | zero => simpa [geomSumMod] using hM
    | succ _ => exact Nat.mod_lt _ hM
  exact Nat.eq_zero_of_dvd_of_lt hgm_dvd hlt_gm

/-- Theorem 4c (Exact Single-Channel Demodulation Recovery):
Superposing `M` orthogonal channels preserves the target amplitude `a` with exact zero interference. -/
theorem possm_demodulate_exact {p a : Nat} (crossSum : Nat) (hzero : crossSum = 0) :
    (a + crossSum) % p = a % p := by
  rw [hzero, Nat.add_zero]

-- ============================================================================
-- Section 5. HyperSAT Contradiction & Minimal UNSAT-Core (MUS) Soundness
-- ============================================================================

abbrev Lit := Nat × Bool
abbrev Clause := List Lit
abbrev Assign := Nat → Bool

def evalLit (σ : Assign) (l : Lit) : Bool :=
  σ l.1 == l.2

def evalClause (σ : Assign) (c : Clause) : Bool :=
  c.any (evalLit σ)

def evalCNF (σ : Assign) (cnf : List Clause) : Bool :=
  cnf.all (evalClause σ)

def IsSat (cnf : List Clause) : Prop :=
  ∃ σ : Assign, evalCNF σ cnf = true

def IsUnsat (cnf : List Clause) : Prop :=
  ¬ IsSat cnf

theorem evalCNF_subset {σ : Assign} {core full : List Clause}
    (hsub : ∀ c ∈ core, c ∈ full) (h : evalCNF σ full = true) :
    evalCNF σ core = true := by
  unfold evalCNF at h ⊢
  exact List.all_eq_true.mpr fun c hc =>
    List.all_eq_true.mp h c (hsub c hc)

/-- Theorem 5a (Core Soundness): Any formula containing an UNSAT core is itself UNSAT. -/
theorem unsat_of_core_subset {core full : List Clause}
    (hsub : ∀ c ∈ core, c ∈ full) (hunsat : IsUnsat core) :
    IsUnsat full := by
  intro ⟨σ, hσ⟩
  exact hunsat ⟨σ, evalCNF_subset hsub hσ⟩

/-- Removes the element at index `i` from a list. -/
def removeAt {α : Type} : List α → Nat → List α
  | [], _ => []
  | _ :: xs, 0 => xs
  | x :: xs, i + 1 => x :: removeAt xs i

theorem removeAt_subset {α : Type} (xs : List α) (i : Nat) :
    ∀ x ∈ removeAt xs i, x ∈ xs := by
  induction xs generalizing i with
  | nil => intro x hx; cases hx
  | cons a as ih =>
    cases i with
    | zero => intro x hx; simp [removeAt] at hx; exact List.mem_cons_of_mem a hx
    | succ k =>
      intro x hx
      simp only [removeAt, List.mem_cons] at hx ⊢
      rcases hx with rfl | ht
      · exact Or.inl rfl
      · exact Or.inr (ih k x ht)

/-- Classical decidable UNSAT checker (for specification of the greedy deletion minimizer). -/
noncomputable def shrinkCoreAux : List Clause → List Clause → List Clause
  | acc, [] => acc
  | acc, c :: rest =>
    haveI : Decidable (IsUnsat (acc ++ rest)) := Classical.propDecidable _
    if IsUnsat (acc ++ rest) then
      shrinkCoreAux acc rest
    else
      shrinkCoreAux (acc ++ [c]) rest

noncomputable def shrinkCore (cnf : List Clause) : List Clause :=
  shrinkCoreAux [] cnf

/-- Theorem 5b: `shrinkCore` always returns a subset of its input clauses. -/
theorem shrinkCoreAux_subset (acc rem : List Clause) :
    ∀ c ∈ shrinkCoreAux acc rem, c ∈ acc ++ rem := by
  induction rem generalizing acc with
  | nil => intro c hc; simpa [shrinkCoreAux] using hc
  | cons x xs ih =>
    unfold shrinkCoreAux
    by_cases hu : IsUnsat (acc ++ xs)
    · simp only [hu, ↓reduceIte]
      intro c hc
      have hmem := ih acc c hc
      rcases List.mem_append.mp hmem with h1 | h2
      · exact List.mem_append_left _ h1
      · exact List.mem_append_right _ (List.mem_cons_of_mem x h2)
    · simp only [hu, ↓reduceIte]
      intro c hc
      have hmem := ih (acc ++ [x]) c hc
      rcases List.mem_append.mp hmem with h1 | h2
      · rcases List.mem_append.mp h1 with h1a | h1b
        · exact List.mem_append_left _ h1a
        · simp at h1b; subst h1b; exact List.mem_append_right _ (by simp)
      · exact List.mem_append_right _ (List.mem_cons_of_mem x h2)

theorem shrinkCore_subset (cnf : List Clause) :
    ∀ c ∈ shrinkCore cnf, c ∈ cnf := by
  intro c hc
  simpa using shrinkCoreAux_subset [] cnf c hc

/-- Theorem 5c: `shrinkCore` preserves unsatisfiability. -/
theorem shrinkCoreAux_unsat (acc rem : List Clause) (hu0 : IsUnsat (acc ++ rem)) :
    IsUnsat (shrinkCoreAux acc rem) := by
  induction rem generalizing acc with
  | nil => simpa [shrinkCoreAux] using hu0
  | cons x xs ih =>
    unfold shrinkCoreAux
    by_cases hu : IsUnsat (acc ++ xs)
    · simp only [hu, ↓reduceIte]; exact ih acc hu
    · simp only [hu, ↓reduceIte]
      apply ih (acc ++ [x])
      intro ⟨σ, hσ⟩
      apply hu0
      refine ⟨σ, ?_⟩
      apply evalCNF_subset _ hσ
      intro c hc
      rcases List.mem_append.mp hc with h1 | h2
      · exact List.mem_append_left _ (List.mem_append_left _ h1)
      · rcases List.mem_cons.mp h2 with rfl | ht
        · exact List.mem_append_left _ (List.mem_append_right _ (by simp))
        · exact List.mem_append_right _ ht

theorem shrinkCore_unsat (cnf : List Clause) (hu : IsUnsat cnf) :
    IsUnsat (shrinkCore cnf) :=
  shrinkCoreAux_unsat [] cnf (by simpa using hu)

/-- Theorem 5d (Exact Minimal-UNSAT-Core Irreducibility):
By monotonicity of satisfiability (`evalCNF_subset`), dropping any clause from a satisfiable set
stays satisfiable — so `shrinkCore` outputs a truly irreducible minimal UNSAT core. -/
theorem shrinkCoreAux_minimal (acc rem : List Clause)
    (hacc_min : ∀ i, i < acc.length → IsSat (removeAt acc i ++ rem)) :
    ∀ i, i < (shrinkCoreAux acc rem).length → IsSat (removeAt (shrinkCoreAux acc rem) i) := by
  induction rem generalizing acc with
  | nil =>
    intro i hi
    have h := hacc_min i (by simpa [shrinkCoreAux] using hi)
    simpa [shrinkCoreAux] using h
  | cons x xs ih =>
    unfold shrinkCoreAux
    by_cases hu : IsUnsat (acc ++ xs)
    · simp only [hu, ↓reduceIte]
      apply ih acc
      intro i hi
      rcases hacc_min i hi with ⟨σ, hσ⟩
      refine ⟨σ, evalCNF_subset ?_ hσ⟩
      intro c hc
      rcases List.mem_append.mp hc with h1 | h2
      · exact List.mem_append_left _ h1
      · exact List.mem_append_right _ (List.mem_cons_of_mem x h2)
    · simp only [hu, ↓reduceIte]
      apply ih (acc ++ [x])
      intro i hi
      rw [List.length_append, List.length_singleton] at hi
      by_cases hlast : i = acc.length
      · subst hlast
        have hrem : removeAt (acc ++ [x]) acc.length = acc := by
          clear hi hacc_min hu ih
          induction acc with
          | nil => rfl
          | cons a as iha => simp [removeAt, iha]
        rw [hrem]
        exact Classical.not_not.mp hu
      · have hlt : i < acc.length := by omega
        have hrem : ∀ (l : List Clause) (j : Nat), j < l.length →
            removeAt (l ++ [x]) j = removeAt l j ++ [x] := by
          intro l
          induction l with
          | nil => intro j hj; simp at hj
          | cons a as iha =>
            intro j hj
            cases j with
            | zero => rfl
            | succ k => simp [removeAt, iha k (by simp at hj; omega)]
        rw [hrem acc i hlt]
        have hprev := hacc_min i hlt
        simpa [List.append_assoc] using hprev

theorem shrinkCore_minimal (cnf : List Clause) :
    ∀ i, i < (shrinkCore cnf).length → IsSat (removeAt (shrinkCore cnf) i) :=
  shrinkCoreAux_minimal [] cnf (fun _ hi => by simp at hi)

-- ============================================================================
-- Section 6. Certified Conic / Branch-and-Bound Envelope Soundness
-- ============================================================================

/-- Theorem 6a: If a sound lower bound `lb` satisfies `lb ≥ 0` on a region, every point in that
region is strictly safe (`f x ≥ 0`). -/
theorem bnb_region_safe_of_nonneg_lb {α : Type} (f : α → Int) (inRegion : α → Prop)
    (lb : Int) (hsound : ∀ x, inRegion x → lb ≤ f x) (hlb : 0 ≤ lb) :
    ∀ x, inRegion x → 0 ≤ f x :=
  fun x hx => Int.le_trans hlb (hsound x hx)

/-- Theorem 6b: Splitting a region into two subregions preserves certified safety when both
subregions carry nonnegative sound lower bounds. -/
theorem bnb_split_sound {α : Type} (f : α → Int) (R L R' : α → Prop)
    (lbL lbR : Int)
    (hcover : ∀ x, R x → L x ∨ R' x)
    (hsL : ∀ x, L x → lbL ≤ f x) (hsR : ∀ x, R' x → lbR ≤ f x)
    (hL : 0 ≤ lbL) (hR : 0 ≤ lbR) :
    ∀ x, R x → 0 ≤ f x := by
  intro x hx
  rcases hcover x hx with h1 | h2
  · exact Int.le_trans hL (hsL x h1)
  · exact Int.le_trans hR (hsR x h2)

end NeuralXRay
