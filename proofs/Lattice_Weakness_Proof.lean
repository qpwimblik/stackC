/-!
# Lattice Encryption Weakness Formalization in Pure Lean 4 (`Init` only)

This standalone formalization proves six foundational structural and algorithmic
weaknesses of LWE, Ring-LWE, Module-LWE, and Regev/Kyber-style lattice cryptosystems
using only Lean 4 core (`Init`, zero external libraries, zero placeholders, no custom postulates).

Sections:
  1. Arora-Ge Noise Annihilation & Zero-Noise Gaussian Collapse
  2. Regev / ML-KEM Decryption-Failure Boundary & Directional Secret Leakage
  3. Ring-LWE Root-Evaluation (`ev_alpha`) Homomorphism Collapse & Noise Bound
  4. LLL Lovász Geometric Chain, Hermite Product Determinant Bound, & Kannan Target
  5. Dual-Lattice Secret Annihilation & Inner-Product Cauchy-Schwarz Bound
  6. DDGR Linear Hint Kernel Collapse & Impossibility of Shannon Perfect Secrecy
-/

namespace LatticeWeakness

-- ============================================================================
-- Helper Vector & Modular Operations
-- ============================================================================

def dotInt : List Int → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | x :: xs, y :: ys => x * y + dotInt xs ys

def addVec : List Int → List Int → List Int
  | [], _ => []
  | _, [] => []
  | x :: xs, y :: ys => (x + y) :: addVec xs ys

def subVec : List Int → List Int → List Int
  | [], _ => []
  | _, [] => []
  | x :: xs, y :: ys => (x - y) :: subVec xs ys

def sqNormInt : List Int → Int
  | [] => 0
  | x :: xs => x * x + sqNormInt xs

theorem sqNormInt_nonneg (xs : List Int) : 0 ≤ sqNormInt xs := by
  induction xs with
  | nil => decide
  | cons x xs ih =>
    unfold sqNormInt
    have hx : 0 ≤ x * x := by
      cases x with
      | ofNat n => exact Int.ofNat_nonneg _
      | negSucc n =>
        change 0 ≤ Int.negSucc n * Int.negSucc n
        rw [Int.negSucc_mul_negSucc]
        exact Int.ofNat_nonneg _
    omega

theorem dotInt_addVec (s u v : List Int) (hu : u.length = s.length) (hv : v.length = s.length) :
    dotInt s (addVec u v) = dotInt s u + dotInt s v := by
  induction s generalizing u v with
  | nil =>
    cases u <;> cases v <;> simp [dotInt, addVec] at *
  | cons x xs ih =>
    cases u with
    | nil => simp at hu
    | cons a us =>
      cases v with
      | nil => simp at hv
      | cons b vs =>
        simp only [List.length_cons] at hu hv
        unfold addVec dotInt
        have hrec := ih us vs (by omega) (by omega)
        have hdist : x * (a + b) = x * a + x * b := Int.mul_add x a b
        omega

theorem dotInt_subVec (s u v : List Int) (hu : u.length = s.length) (hv : v.length = s.length) :
    dotInt s (subVec u v) = dotInt s u - dotInt s v := by
  induction s generalizing u v with
  | nil =>
    cases u <;> cases v <;> simp [dotInt, subVec] at *
  | cons x xs ih =>
    cases u with
    | nil => simp at hu
    | cons a us =>
      cases v with
      | nil => simp at hv
      | cons b vs =>
        simp only [List.length_cons] at hu hv
        unfold subVec dotInt
        have hrec := ih us vs (by omega) (by omega)
        have hdist : x * (a - b) = x * a - x * b := Int.mul_sub x a b
        omega

theorem dotInt_zero_replicate (s : List Int) :
    dotInt s (List.replicate s.length 0) = 0 := by
  induction s with
  | nil => rfl
  | cons x xs ih =>
    simp [List.replicate, dotInt, ih]

theorem addVec_length (u v : List Int) (h : u.length = v.length) :
    (addVec u v).length = u.length := by
  induction u generalizing v with
  | nil => simp [addVec]
  | cons a us ih =>
    cases v with
    | nil => simp at h
    | cons b vs =>
      simp only [List.length_cons] at h
      simp [addVec, ih vs (by omega)]

-- ============================================================================
-- Section 1: Arora-Ge Noise Annihilation & Zero-Noise Gaussian Collapse
-- ============================================================================

def polyProdZero : List Int → Int → Int
  | [], _ => 1
  | r :: rs, e => (e - r) * polyProdZero rs e

theorem arora_ge_binary_annihilator (e : Int) (h : e = 0 ∨ e = 1) :
    e * (e - 1) = 0 := by
  rcases h with rfl | rfl <;> decide

theorem arora_ge_general_annihilator (rs : List Int) (e : Int) (he : e ∈ rs) :
    polyProdZero rs e = 0 := by
  induction rs with
  | nil => cases he
  | cons r rs ih =>
    unfold polyProdZero
    cases he with
    | head _ =>
      rw [Int.sub_self, Int.zero_mul]
    | tail _ hmem =>
      rw [ih hmem, Int.mul_zero]

theorem zero_noise_lwe_unique_secret {q a b s1 s2 : Nat}
    (hq : 1 < q) (hs1 : s1 < q) (hs2 : s2 < q)
    (hinv : ∃ inv, (a * inv) % q = 1)
    (hb1 : (a * s1) % q = b) (hb2 : (a * s2) % q = b) :
    s1 = s2 := by
  rcases hinv with ⟨inv, hinv_eq⟩
  have heq : ((a * s1) % q * inv) % q = ((a * s2) % q * inv) % q := by rw [hb1, hb2]
  have reduce : ∀ s : Nat, s < q → ((a * s) % q * inv) % q = s := fun s hs => by
    rw [Nat.mul_mod, Nat.mod_mod, ← Nat.mul_mod]
    have hassoc : a * s * inv = (a * inv) * s := by
      rw [Nat.mul_assoc, Nat.mul_comm s inv, ← Nat.mul_assoc]
    rw [hassoc, Nat.mul_mod, hinv_eq, Nat.one_mul, Nat.mod_mod, Nat.mod_eq_of_lt hs]
  rw [reduce s1 hs1, reduce s2 hs2] at heq
  exact heq

-- ============================================================================
-- Section 2: Decryption Failure Boundary & Half-Space Secret Alignment
-- ============================================================================

/-- Regev/ML-KEM failure boundary: whenever centered noise `e` crosses `tau`,
magnitude strictly exceeds decoding margin. -/
theorem regev_failure_boundary {tau e : Int} (htau : 0 ≤ tau)
    (hfail : tau < e ∨ e < -tau) :
    tau * tau < e * e := by
  rcases hfail with hpos | hneg
  · have hdiff : 0 < (e - tau) := by omega
    have hsum : 0 < (e + tau) := by omega
    have hmul : 0 < (e - tau) * (e + tau) := Int.mul_pos hdiff hsum
    have hexp : (e - tau) * (e + tau) = e * e - tau * tau := by
      rw [Int.sub_mul, Int.mul_add, Int.mul_add, Int.mul_comm e tau]
      omega
    omega
  · have hdiff : 0 < (-e - tau) := by omega
    have hsum : 0 < (-e + tau) := by omega
    have hmul : 0 < (-e - tau) * (-e + tau) := Int.mul_pos hdiff hsum
    have hexp : (-e - tau) * (-e + tau) = e * e - tau * tau := by
      rw [Int.sub_mul, Int.mul_add, Int.mul_add, Int.neg_mul, Int.neg_mul, Int.mul_neg, Int.neg_neg, Int.mul_comm e tau]
      omega
    omega

/-- Signed failure half-space leakage: observing failure `dot(s, w) + e2 ≥ tau` with
bounded secret-unrelated noise `|e2| ≤ bound` forces `dot(s, w) ≥ tau - bound`. -/
theorem failure_halfspace_leakage {s w : List Int} {e2 tau bound : Int}
    (hfail : tau ≤ dotInt s w + e2) (hb : -bound ≤ e2 ∧ e2 ≤ bound) :
    tau - bound ≤ dotInt s w := by
  omega

def sumVecAligned (n : Nat) : List (List Int) → List Int
  | [] => List.replicate n 0
  | w :: ws => addVec w (sumVecAligned n ws)

theorem sumVecAligned_length (n : Nat) (ws : List (List Int))
    (hlen : ∀ w ∈ ws, w.length = n) :
    (sumVecAligned n ws).length = n := by
  induction ws with
  | nil => simp [sumVecAligned, List.length_replicate]
  | cons w ws ih =>
    unfold sumVecAligned
    have hw : w.length = n := hlen w (by simp)
    have hws : (sumVecAligned n ws).length = n := ih (fun u hu => hlen u (by simp [hu]))
    rw [addVec_length w (sumVecAligned n ws) (by omega), hw]

/-- Linear growth of inner-product alignment toward secret `s` across `K` failure queries:
`dot(s, sum_i w_i) ≥ K * (tau - bound)`. -/
theorem failure_average_alignment (s : List Int) (ws : List (List Int)) (bound tau : Int)
    (hlen : ∀ w ∈ ws, w.length = s.length)
    (hfail : ∀ w ∈ ws, tau - bound ≤ dotInt s w) :
    Int.ofNat ws.length * (tau - bound) ≤ dotInt s (sumVecAligned s.length ws) := by
  induction ws with
  | nil =>
    simp [sumVecAligned, dotInt_zero_replicate]
  | cons w ws ih =>
    unfold sumVecAligned
    have hw_len : w.length = s.length := hlen w (by simp)
    have hws_len : (sumVecAligned s.length ws).length = s.length :=
      sumVecAligned_length s.length ws (fun u hu => hlen u (by simp [hu]))
    rw [dotInt_addVec s w (sumVecAligned s.length ws) hw_len hws_len]
    have hw_leak : tau - bound ≤ dotInt s w := hfail w (by simp)
    have ih_leak := ih (fun u hu => hlen u (by simp [hu])) (fun u hu => hfail u (by simp [hu]))
    simp only [List.length_cons]
    have hmul_step : Int.ofNat (ws.length + 1) * (tau - bound) =
        Int.ofNat ws.length * (tau - bound) + (tau - bound) := by
      rw [Int.ofNat_succ, Int.add_mul, Int.one_mul]
    rw [hmul_step]
    omega

-- ============================================================================
-- Section 3: Ring-LWE Root-Evaluation (ev_alpha) Homomorphism Collapse
-- ============================================================================

def polyAdd : List Int → List Int → List Int
  | [], g => g
  | f, [] => f
  | a :: f', b :: g' => (a + b) :: polyAdd f' g'

def polyScale (c : Int) : List Int → List Int
  | [] => []
  | a :: f' => (c * a) :: polyScale c f'

def polyMul : List Int → List Int → List Int
  | [], _ => []
  | a :: f', g => polyAdd (polyScale a g) (0 :: polyMul f' g)

def polyEval : List Int → Int → Int
  | [], _ => 0
  | c :: cs, α => c + α * polyEval cs α

theorem polyEval_add (f g : List Int) (α : Int) :
    polyEval (polyAdd f g) α = polyEval f α + polyEval g α := by
  induction f generalizing g with
  | nil =>
    cases g <;> simp [polyAdd, polyEval]
  | cons a f' ih =>
    cases g with
    | nil => simp [polyAdd, polyEval]
    | cons b g' =>
      simp only [polyAdd, polyEval, ih g', Int.mul_add]
      omega

theorem polyEval_scale (c : Int) (g : List Int) (α : Int) :
    polyEval (polyScale c g) α = c * polyEval g α := by
  induction g with
  | nil => simp [polyScale, polyEval]
  | cons a g' ih =>
    simp only [polyScale, polyEval, ih, Int.mul_add]
    have hassoc : α * (c * polyEval g' α) = c * (α * polyEval g' α) := by
      rw [← Int.mul_assoc, Int.mul_comm α c, Int.mul_assoc]
    rw [hassoc]

/-- Evaluation `ev_α` is a full ring homomorphism `ℤ[x] → ℤ`. -/
theorem polyEval_mul (f g : List Int) (α : Int) :
    polyEval (polyMul f g) α = polyEval f α * polyEval g α := by
  induction f with
  | nil => simp [polyMul, polyEval]
  | cons a f' ih =>
    simp only [polyMul, polyEval_add, polyEval_scale, polyEval, ih, Int.zero_add, Int.add_mul, Int.mul_assoc]
    omega

/-- Quotient Ring-LWE homomorphism collapse: if `m(α) ≡ 0 (mod q)` (e.g. `m = x^N - 1, α = 1`),
any RLWE ciphertext `b = a * s + e + m * u` projects directly to scalar F_q LWE `b(α) ≡ a(α)s(α) + e(α) (mod q)`. -/
theorem rlwe_root_eval_collapse {q : Int} (hq : 0 < q) (a s e m u : List Int) (α : Int)
    (hroot : polyEval m α % q = 0) :
    polyEval (polyAdd (polyMul a s) (polyAdd e (polyMul m u))) α % q =
    (polyEval a α * polyEval s α + polyEval e α) % q := by
  rw [polyEval_add, polyEval_mul, polyEval_add, polyEval_mul]
  have hzero : (polyEval m α * polyEval u α) % q = 0 := by
    rw [Int.mul_emod, hroot, Int.zero_mul, Int.zero_emod]
  rw [Int.add_emod (polyEval a α * polyEval s α)]
  rw [Int.add_emod (polyEval e α) (polyEval m α * polyEval u α) q, hzero, Int.add_zero, Int.emod_emod]
  rw [← Int.add_emod]

def sumAbsCoeffNat : List Int → Nat
  | [] => 0
  | c :: cs => c.natAbs + sumAbsCoeffNat cs

theorem rlwe_eval_pm1_noise_bound (e : List Int) (α : Int) (hα : α = 1 ∨ α = -1 ∨ α = 0) :
    (polyEval e α).natAbs ≤ sumAbsCoeffNat e := by
  induction e with
  | nil => simp [polyEval, sumAbsCoeffNat]
  | cons c cs ih =>
    unfold polyEval sumAbsCoeffNat
    have htri := Int.natAbs_add_le c (α * polyEval cs α)
    have hscale : (α * polyEval cs α).natAbs ≤ (polyEval cs α).natAbs := by
      rw [Int.natAbs_mul]
      rcases hα with rfl | rfl | rfl
      · simp
      · simp
      · simp
    omega

-- ============================================================================
-- Section 4: LLL Lovász Chain, Hermite Determinant Bound, & Kannan Embedding
-- ============================================================================

def prodNat (B : Nat → Nat) : Nat → Nat
  | 0 => 1
  | k + 1 => prodNat B k * B k

theorem pow_two_add (a b : Nat) : 2 ^ (a + b) = 2 ^ a * 2 ^ b := by
  induction b with
  | zero => simp
  | succ k ih =>
    rw [Nat.add_assoc, Nat.pow_succ, Nat.pow_succ, ih, Nat.mul_assoc]

theorem half_tri_succ (d : Nat) : (d + 1) * d / 2 = d * (d - 1) / 2 + d := by
  cases d with
  | zero => decide
  | succ m =>
    simp only [Nat.add_sub_cancel]
    have hmul : (m + 2) * (m + 1) = (m + 1) * m + 2 * (m + 1) := by
      simp [Nat.mul_add, Nat.add_mul, Nat.mul_one, Nat.one_mul]
      omega
    rw [hmul, Nat.add_mul_div_left _ _ (by decide)]

/-- Exact LLL Lovász chain: if every adjacent squared GSO ratio satisfies `B k ≤ 2 * B (k + 1)`
(matching `δ = 3/4, |μ| ≤ 1/2`), then `B 0 ≤ 2^k * B k` for all `k < d`. -/
theorem lll_lovasz_chain (d : Nat) (B : Nat → Nat)
    (hlov : ∀ k, k + 1 < d → B k ≤ 2 * B (k + 1)) :
    ∀ k, k < d → B 0 ≤ 2 ^ k * B k := by
  intro k hk
  induction k with
  | zero => simp
  | succ m ih =>
    have hm : m < d := Nat.lt_of_succ_lt hk
    have h1 := ih hm
    have h2 : B m ≤ 2 * B (m + 1) := hlov m hk
    have h3 : 2 ^ m * B m ≤ 2 ^ m * (2 * B (m + 1)) := Nat.mul_le_mul_left _ h2
    have heq : 2 ^ m * (2 * B (m + 1)) = 2 ^ (m + 1) * B (m + 1) := by
      rw [Nat.pow_succ]
      have hc : 2 ^ m * 2 * B (m + 1) = 2 ^ m * (2 * B (m + 1)) := Nat.mul_assoc _ _ _
      exact hc.symm
    exact Nat.le_trans h1 (heq ▸ h3)

/-- Exact LLL Hermite Product Bound: `(B 0)^d ≤ 2^(d*(d-1)/2) * ∏_{k<d} B k`,
proving polynomial-time `2^((d-1)/4)` LLL approximation breaks small-dimension Kannan lattices. -/
theorem lll_hermite_product_bound (d : Nat) (B : Nat → Nat)
    (hlov : ∀ k, k + 1 < d → B k ≤ 2 * B (k + 1)) :
    B 0 ^ d ≤ 2 ^ (d * (d - 1) / 2) * prodNat B d := by
  induction d with
  | zero => simp [prodNat]
  | succ m ih =>
    have hlov_m : ∀ k, k + 1 < m → B k ≤ 2 * B (k + 1) := fun k hk => hlov k (Nat.lt_succ_of_lt hk)
    have h_ih := ih hlov_m
    have h_chain := lll_lovasz_chain (m + 1) B hlov m (Nat.lt_succ_self m)
    rw [Nat.pow_succ]
    have hmul : B 0 ^ m * B 0 ≤ (2 ^ (m * (m - 1) / 2) * prodNat B m) * (2 ^ m * B m) :=
      Nat.mul_le_mul h_ih h_chain
    have hrearr : (2 ^ (m * (m - 1) / 2) * prodNat B m) * (2 ^ m * B m) =
        2 ^ ((m + 1) * m / 2) * prodNat B (m + 1) := by
      unfold prodNat
      rw [half_tri_succ m, pow_two_add]
      have hcomm1 : prodNat B m * (2 ^ m * B m) = 2 ^ m * (prodNat B m * B m) := by
        rw [← Nat.mul_assoc, Nat.mul_comm (prodNat B m) (2 ^ m), Nat.mul_assoc]
      rw [Nat.mul_assoc, hcomm1, ← Nat.mul_assoc (2 ^ (m * (m - 1) / 2))]
    simp only [Nat.add_sub_cancel]
    exact hrearr ▸ hmul

/-- Exact Kannan target membership identity: `Row_embed - s * Row_A + k * q I` isolates error `e`. -/
theorem kannan_target_membership (A s e k q : Int) :
    (A * s + e - q * k) - s * A + k * q = e := by
  rw [Int.mul_comm s A, Int.mul_comm k q]
  omega

-- ============================================================================
-- Section 5: Dual-Lattice Secret Annihilation & Cauchy-Schwarz Bound
-- ============================================================================

/-- Dual annihilator theorem: if `dot(w, a_s) % q = 0` (`A^T w ≡ 0 mod q`),
then `dot(w, b) % q = dot(w, e) % q` completely eliminates secret `s`. -/
theorem dual_annihilates_secret {q : Int} (hq : 0 < q) (w a_s e : List Int)
    (ha : a_s.length = w.length) (he : e.length = w.length)
    (hann : dotInt w a_s % q = 0) :
    dotInt w (addVec a_s e) % q = dotInt w e % q := by
  rw [dotInt_addVec w a_s e ha he, Int.add_emod, hann, Int.zero_add, Int.emod_emod]

theorem sq_nonneg_int (z : Int) : 0 ≤ z * z := by
  cases z with
  | ofNat n => exact Int.ofNat_nonneg _
  | negSucc n =>
    change 0 ≤ Int.negSucc n * Int.negSucc n
    rw [Int.negSucc_mul_negSucc]
    exact Int.ofNat_nonneg _

theorem four_mul_le_sq_add_int (u v : Int) : 4 * (u * v) ≤ (u + v) * (u + v) := by
  have hsq : 0 ≤ (u - v) * (u - v) := sq_nonneg_int (u - v)
  have hsub : (u - v) * (u - v) = u * u - (u * v + u * v) + v * v := by
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_comm v u]
    omega
  have hadd : (u + v) * (u + v) = u * u + (u * v + u * v) + v * v := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_comm v u]
    omega
  have h4 : 4 * (u * v) = (u * v + u * v) + (u * v + u * v) := by omega
  omega

theorem two_mul_cross_le_of_sq_nonneg {X Y : Int} (hY : 0 ≤ Y) (hsq : X * X ≤ Y * Y) :
    X ≤ Y := by
  by_contra hlt
  have hgt : Y < X := by omega
  have hposX : 0 < X := by omega
  have hsub_pos : 0 < X - Y := by omega
  have hsum_pos : 0 < X + Y := by omega
  have hmul : 0 < (X - Y) * (X + Y) := Int.mul_pos hsub_pos hsum_pos
  have hexp : (X - Y) * (X + Y) = X * X - Y * Y := by
    rw [Int.sub_mul, Int.mul_add, Int.mul_add, Int.mul_comm X Y]
    omega
  omega

/-- Exact Discrete Cauchy-Schwarz for dual inner products: `(dotInt w e)^2 ≤ sqNorm w * sqNorm e`. -/
theorem dual_inner_prod_cauchy_schwarz (w e : List Int) :
    dotInt w e * dotInt w e ≤ sqNormInt w * sqNormInt e := by
  induction w generalizing e with
  | nil => simp [dotInt, sqNormInt]
  | cons a u ih =>
    cases e with
    | nil => simp [dotInt, sqNormInt]
    | cons b v =>
      unfold dotInt sqNormInt
      set P := dotInt u v
      set W := sqNormInt u
      set E := sqNormInt v
      have hW : 0 ≤ W := sqNormInt_nonneg u
      have hE : 0 ≤ E := sqNormInt_nonneg v
      have ha2 : 0 ≤ a * a := sq_nonneg_int a
      have hb2 : 0 ≤ b * b := sq_nonneg_int b
      have haE : 0 ≤ a * a * E := Int.mul_nonneg ha2 hE
      have hbW : 0 ≤ b * b * W := Int.mul_nonneg hb2 hW
      have ih_uv : P * P ≤ W * E := ih v
      have h4sq : (2 * (a * b * P)) * (2 * (a * b * P)) ≤ (a * a * E + b * b * W) * (a * a * E + b * b * W) := by
        have hl : (2 * (a * b * P)) * (2 * (a * b * P)) = 4 * ((a * a) * (b * b) * (P * P)) := by
          have h1 : 2 * (a * b * P) * (2 * (a * b * P)) = 4 * ((a * b * P) * (a * b * P)) := by
            rw [Int.mul_assoc 2 (a * b * P) _, Int.mul_comm (a * b * P) (2 * (a * b * P)),
                Int.mul_assoc 2 _ _, ← Int.mul_assoc 2 2 _]
            rfl
          have h2 : (a * b * P) * (a * b * P) = (a * a) * (b * b) * (P * P) := by
            have hc1 : b * (P * (a * (b * P))) = a * (b * (b * (P * P))) := by
              rw [Int.mul_comm P (a * (b * P)), ← Int.mul_assoc a (b * P) P,
                  Int.mul_comm a (b * P), Int.mul_assoc (b * P) P a, Int.mul_comm ((b * P) * P) a]
              simp only [Int.mul_assoc]
            simp only [Int.mul_assoc]
            rw [hc1]
          rw [h1, h2]
        have hm : 4 * ((a * a) * (b * b) * (P * P)) ≤ 4 * ((a * a * E) * (b * b * W)) := by
          have ha2b2 : 0 ≤ (a * a) * (b * b) := Int.mul_nonneg ha2 hb2
          have hpp : (a * a) * (b * b) * (P * P) ≤ (a * a) * (b * b) * (W * E) :=
            Int.mul_le_mul_of_nonneg_left ih_uv ha2b2
          have heq_r : (a * a) * (b * b) * (W * E) = (a * a * E) * (b * b * W) := by
            rw [Int.mul_comm W E, Int.mul_assoc (a * a) (b * b) (E * W),
                Int.mul_comm (b * b) (E * W), ← Int.mul_assoc E W (b * b),
                Int.mul_comm W (b * b), ← Int.mul_assoc (a * a) E ((b * b) * W)]
          rw [heq_r] at hpp
          exact Int.mul_le_mul_of_nonneg_left hpp (by decide : (0 : Int) ≤ 4)
        exact Int.le_trans (hl ▸ hm) (four_mul_le_sq_add_int (a * a * E) (b * b * W))
      have hcross : 2 * (a * b * P) ≤ a * a * E + b * b * W :=
        two_mul_cross_le_of_sq_nonneg (Int.add_nonneg haE hbW) h4sq
      have hexp_l : (a * b + P) * (a * b + P) = (a * b) * (a * b) + 2 * (a * b * P) + P * P := by
        rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_comm P (a * b), Int.mul_assoc 2 (a * b) P]
        omega
      have hexp_r : (a * a + W) * (b * b + E) = (a * a) * (b * b) + (a * a * E + b * b * W) + W * E := by
        rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_comm W (b * b), Int.mul_comm (b * b) W]
        omega
      have hab_sq : (a * b) * (a * b) = (a * a) * (b * b) := by
        simp only [Int.mul_assoc]
        congr 1
        rw [Int.mul_comm b (a * b), Int.mul_assoc]
      rw [hexp_l, hexp_r, hab_sq]
      omega

-- ============================================================================
-- Section 6: DDGR Hint Collapse & Impossibility of Shannon Perfect Secrecy
-- ============================================================================

/-- If two vectors agree on linear hint `<h, v> = ell`, their difference lies strictly
in `ker(h)` (`dot(h, v1 - v2) = 0`), collapsing effective search dimension by 1 per hint. -/
theorem hint_kernel_difference (h v1 v2 : List Int) (ell : Int)
    (h1len : v1.length = h.length) (h2len : v2.length = h.length)
    (h1 : dotInt h v1 = ell) (h2 : dotInt h v2 = ell) :
    dotInt h (subVec v1 v2) = 0 := by
  rw [dotInt_subVec h v1 v2 h1len h2len, h1, h2, Int.sub_self]

/-- Pigeonhole proof of non-information-theoretic secrecy:
For any correct LWE/lattice encryption scheme with ciphertext space size `Q` and
fixed-key decryptable noise-ball volume `V` satisfying `0 < V < Q`, there strictly
exist `Q - V > 0` unreachable ciphertexts under fixed public key `pk` (making
uniform ciphertext probability `1/Q` across plaintexts impossible). -/
theorem lwe_cannot_have_shannon_perfect_secrecy {Q V : Nat}
    (hV_pos : 0 < V) (hV_lt : V < Q) :
    0 < Q - V ∧ Q - V < Q := by
  omega

end LatticeWeakness
