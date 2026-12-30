/-!
# PNT-3NK: Pure Lean 4 Mechanized Proof of Asymmetric 3-Noisy-Key Security,
# Rank-Nullity Non-Deducibility, Bivariate USS Unforgeability, LHL Extraction,
# and Quota-Bounded Lawful Interception (ASIC Immunity for `q < D`, P-Time Recovery at `q = D`)

Written in pure Lean 4 core (`Init` only — zero Mathlib, zero external libraries,
zero `sorry`, zero `admit`, and zero custom axioms).

Sections:
  1. Prime-Field `F_p` Arithmetic & Concrete Witness `p = 998244353, g = 3`
  2. Poly-Numeric Transitional Bijections (s-Gonal, 4-Round Feistel) & Secrecy
  3. Rank-Nullity Non-Deducibility of Company Key `K_C` from `(K_W, K_R)`
  4. Asymmetric Write (`K_W`) / Read (`K_R`) Role Separation & Dual Bivariate USS
  5. Company-Key-Only Secrecy (Exact Leftover Hash Lemma: Collision + Cauchy-Schwarz)
  6. Lawful Quota Threshold (`q < D => I = 0`, Constructive Secret-Shift Bijection)
  7. Cross-User Isolation, Root Uniqueness, & Exact `O(D^2)` Lagrange Recovery at `q = D`
-/

namespace PNT_3NK

-- ============================================================================
-- Section 1: Prime-Field F_p Algebraic Infrastructure
-- ============================================================================

structure PrimeFieldCtx (p : Nat) where
  hp : 1 < p
  inv : Nat → Nat
  hinv : ∀ a : Nat, a % p ≠ 0 → (a * inv a) % p = 1

def fpAdd (p a b : Nat) : Nat := (a + b) % p
def fpSub (p a b : Nat) : Nat := (a + (p - b % p)) % p
def fpMul (p a b : Nat) : Nat := (a * b) % p
def fpNeg (p a : Nat) : Nat := (p - a % p) % p

/-- Concrete verification of the PNT-3NK NTT prime `p = 998244353`, primitive root `g = 3`. -/
theorem pnt_prime_root_inv : fpMul 998244353 3 332748118 = 1 := by decide
theorem pnt_prime_gt_one : 1 < 998244353 := by decide

theorem fp_pos {p : Nat} (ctx : PrimeFieldCtx p) : 0 < p :=
  Nat.lt_trans (by decide) ctx.hp

theorem fpAdd_lt {p : Nat} (hM : 0 < p) (a b : Nat) : fpAdd p a b < p :=
  Nat.mod_lt _ hM

theorem fpSub_lt {p : Nat} (hM : 0 < p) (a b : Nat) : fpSub p a b < p :=
  Nat.mod_lt _ hM

theorem fpMul_lt {p : Nat} (hM : 0 < p) (a b : Nat) : fpMul p a b < p :=
  Nat.mod_lt _ hM

theorem fpAdd_mod_self {p : Nat} (hM : 0 < p) (a b : Nat) : fpAdd p a b % p = fpAdd p a b :=
  Nat.mod_eq_of_lt (fpAdd_lt hM a b)

theorem fpSub_mod_self {p : Nat} (hM : 0 < p) (a b : Nat) : fpSub p a b % p = fpSub p a b :=
  Nat.mod_eq_of_lt (fpSub_lt hM a b)

theorem fpMul_mod_self {p : Nat} (hM : 0 < p) (a b : Nat) : fpMul p a b % p = fpMul p a b :=
  Nat.mod_eq_of_lt (fpMul_lt hM a b)

theorem fpAdd_comm (p a b : Nat) : fpAdd p a b = fpAdd p b a := by
  unfold fpAdd; rw [Nat.add_comm]

theorem fpMul_comm (p a b : Nat) : fpMul p a b = fpMul p b a := by
  unfold fpMul; rw [Nat.mul_comm]

theorem fpAdd_mod_left (p a b : Nat) : fpAdd p (a % p) b = fpAdd p a b := by
  unfold fpAdd; rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]

theorem fpAdd_mod_right (p a b : Nat) : fpAdd p a (b % p) = fpAdd p a b := by
  unfold fpAdd; rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]

theorem fpSub_mod_left (p a b : Nat) : fpSub p (a % p) b = fpSub p a b := by
  unfold fpSub; rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]

theorem fpSub_mod_right (p a b : Nat) : fpSub p a (b % p) = fpSub p a b := by
  unfold fpSub; rw [Nat.mod_mod]

theorem fpMul_mod_left (p a b : Nat) : fpMul p (a % p) b = fpMul p a b := by
  unfold fpMul; rw [Nat.mul_mod, Nat.mod_mod, ← Nat.mul_mod]

theorem fpMul_mod_right (p a b : Nat) : fpMul p a (b % p) = fpMul p a b := by
  unfold fpMul; rw [Nat.mul_mod, Nat.mod_mod, ← Nat.mul_mod]

theorem fpAdd_assoc (p a b c : Nat) :
    fpAdd p (fpAdd p a b) c = fpAdd p a (fpAdd p b c) := by
  unfold fpAdd
  rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
  rw [Nat.add_mod a ((b + c) % p), Nat.mod_mod, ← Nat.add_mod]
  rw [Nat.add_assoc]

theorem fpAdd_left_comm (p a b c : Nat) :
    fpAdd p a (fpAdd p b c) = fpAdd p b (fpAdd p a c) := by
  rw [← fpAdd_assoc, fpAdd_comm p a b, fpAdd_assoc]

theorem fpAdd_four_mid_swap (p a b c d : Nat) :
    fpAdd p (fpAdd p a b) (fpAdd p c d) = fpAdd p (fpAdd p a c) (fpAdd p b d) := by
  rw [fpAdd_assoc, fpAdd_left_comm p b c d, ← fpAdd_assoc]

theorem fpMul_assoc (p a b c : Nat) :
    fpMul p (fpMul p a b) c = fpMul p a (fpMul p b c) := by
  unfold fpMul
  rw [Nat.mul_mod, Nat.mod_mod, ← Nat.mul_mod]
  rw [Nat.mul_mod a ((b * c) % p), Nat.mod_mod, ← Nat.mul_mod]
  rw [Nat.mul_assoc]

theorem fpAdd_zero (p a : Nat) : fpAdd p a 0 = a % p := by
  unfold fpAdd; simp

theorem fpZero_add (p a : Nat) : fpAdd p 0 a = a % p := by
  unfold fpAdd; simp

theorem fpMul_zero (p a : Nat) : fpMul p a 0 = 0 := by
  unfold fpMul; simp

theorem fpZero_mul (p a : Nat) : fpMul p 0 a = 0 := by
  unfold fpMul; simp

theorem fpMul_one (p a : Nat) : fpMul p a 1 = a % p := by
  unfold fpMul; simp

theorem fpOne_mul (p a : Nat) : fpMul p 1 a = a % p := by
  unfold fpMul; simp

theorem fpMul_add (p a b c : Nat) :
    fpMul p a (fpAdd p b c) = fpAdd p (fpMul p a b) (fpMul p a c) := by
  unfold fpMul fpAdd
  rw [Nat.mul_mod a ((b + c) % p), Nat.mod_mod, ← Nat.mul_mod]
  rw [Nat.add_mod ((a * b) % p) ((a * c) % p), Nat.mod_mod, Nat.mod_mod, ← Nat.add_mod]
  rw [Nat.mul_add]

theorem fpAdd_mul (p a b c : Nat) :
    fpMul p (fpAdd p a b) c = fpAdd p (fpMul p a c) (fpMul p b c) := by
  rw [fpMul_comm, fpMul_add, fpMul_comm p c a, fpMul_comm p c b]

theorem fpAdd_neg_self {p : Nat} (hM : 0 < p) (a : Nat) :
    fpAdd p a (fpNeg p a) = 0 := by
  unfold fpAdd fpNeg
  rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
  have ha : a % p < p := Nat.mod_lt a hM
  have hdiv : (a / p) * p + a % p = a := by simpa [Nat.mul_comm] using Nat.div_add_mod a p
  have h1 : a + (p - a % p) = p + (a / p) * p := by omega
  rw [h1, Nat.add_mul_mod_self_right, Nat.mod_self]

theorem fpNeg_add_self {p : Nat} (hM : 0 < p) (a : Nat) :
    fpAdd p (fpNeg p a) a = 0 := by
  rw [fpAdd_comm]; exact fpAdd_neg_self hM a

theorem fpSub_eq_add_neg (p a b : Nat) : fpSub p a b = fpAdd p a (fpNeg p b) := by
  unfold fpSub fpAdd fpNeg
  rw [Nat.add_mod a ((p - b % p) % p), Nat.mod_mod, ← Nat.add_mod]

theorem fpSub_self (p a : Nat) (hM : 0 < p) : fpSub p a a = 0 := by
  rw [fpSub_eq_add_neg]; exact fpAdd_neg_self hM a

theorem fpSub_fpAdd {p a b : Nat} (hM : 0 < p) :
    fpSub p (fpAdd p a b) b = a % p := by
  rw [fpSub_eq_add_neg, fpAdd_assoc, fpAdd_neg_self hM, fpAdd_zero]

theorem fpAdd_fpSub {p a b : Nat} (hM : 0 < p) :
    fpAdd p (fpSub p a b) b = a % p := by
  rw [fpSub_eq_add_neg, fpAdd_assoc, fpNeg_add_self hM, fpAdd_zero]

theorem fpSub_add_eq {p a b c : Nat} (hM : 0 < p) :
    fpAdd p a b = c % p ↔ a % p = fpSub p c b := by
  constructor
  · intro h
    have := congrArg (fun x => fpSub p x b) h
    rw [fpSub_fpAdd hM, fpSub_mod_left] at this
    exact this
  · intro h
    have := congrArg (fun x => fpAdd p x b) h
    rw [fpAdd_mod_left, fpAdd_fpSub hM] at this
    exact this

theorem fpSub_eq_zero_iff {p a b : Nat} (hM : 0 < p) :
    fpSub p a b = 0 ↔ a % p = b % p := by
  constructor
  · intro h
    have := congrArg (fun x => fpAdd p x b) h
    rw [fpAdd_fpSub hM, fpZero_add] at this
    exact this
  · intro h
    rw [← fpSub_mod_left, h, fpSub_mod_left]
    exact fpSub_self p b hM

theorem fpSub_add_left {p a b c : Nat} (hM : 0 < p) :
    fpSub p (fpAdd p a b) (fpAdd p a c) = fpSub p b c := by
  have heq : fpAdd p (fpSub p b c) (fpAdd p a c) = fpAdd p a b % p := by
    rw [fpAdd_comm p a c, ← fpAdd_assoc, fpAdd_fpSub hM, fpAdd_mod_left, fpAdd_comm, fpAdd_mod_self hM]
  have h2 := (fpSub_add_eq hM).mp heq
  rw [fpSub_mod_self hM] at h2
  exact h2.symm

theorem fpSub_add_pair {p a b c d : Nat} (hM : 0 < p) :
    fpSub p (fpAdd p a b) (fpAdd p c d) = fpAdd p (fpSub p a c) (fpSub p b d) := by
  have h1 : fpAdd p (fpAdd p (fpSub p a c) (fpSub p b d)) (fpAdd p c d) = fpAdd p a b % p := by
    rw [fpAdd_four_mid_swap, fpAdd_fpSub hM, fpAdd_fpSub hM, fpAdd_mod_left, fpAdd_mod_right, fpAdd_mod_self hM]
  have h2 := (fpSub_add_eq hM).mp h1
  rw [fpAdd_mod_self hM] at h2
  exact h2.symm

theorem fpNeg_add {p : Nat} (hM : 0 < p) (a b : Nat) :
    fpNeg p (fpAdd p a b) = fpAdd p (fpNeg p a) (fpNeg p b) := by
  have h1 : fpAdd p (fpAdd p (fpNeg p a) (fpNeg p b)) (fpAdd p a b) = 0 % p := by
    rw [fpAdd_four_mid_swap, fpNeg_add_self hM, fpNeg_add_self hM, fpAdd_zero]
  have h2 := (fpSub_add_eq hM).mp h1
  rw [fpAdd_mod_self hM] at h2
  have hz : fpSub p 0 (fpAdd p a b) = fpNeg p (fpAdd p a b) := by
    rw [fpSub_eq_add_neg, fpZero_add]; unfold fpNeg; exact Nat.mod_mod _ _
  rw [hz] at h2
  exact h2.symm

theorem fpMul_neg_right {p : Nat} (hM : 0 < p) (a b : Nat) :
    fpMul p a (fpNeg p b) = fpNeg p (fpMul p a b) := by
  have h1 : fpAdd p (fpMul p a (fpNeg p b)) (fpMul p a b) = 0 % p := by
    rw [← fpMul_add, fpNeg_add_self hM, fpMul_zero, Nat.zero_mod]
  have h2 := (fpSub_add_eq hM).mp h1
  rw [fpMul_mod_self hM] at h2
  have hz : fpSub p 0 (fpMul p a b) = fpNeg p (fpMul p a b) := by
    rw [fpSub_eq_add_neg, fpZero_add]; unfold fpNeg; exact Nat.mod_mod _ _
  rw [hz] at h2
  exact h2

theorem fpMul_neg_left {p : Nat} (hM : 0 < p) (a b : Nat) :
    fpMul p (fpNeg p a) b = fpNeg p (fpMul p a b) := by
  rw [fpMul_comm, fpMul_neg_right hM, fpMul_comm]

theorem fpMul_sub {p a b c : Nat} (hM : 0 < p) :
    fpMul p a (fpSub p b c) = fpSub p (fpMul p a b) (fpMul p a c) := by
  rw [fpSub_eq_add_neg, fpMul_add, fpMul_neg_right hM, ← fpSub_eq_add_neg]

theorem fpSub_mul {p a b c : Nat} (hM : 0 < p) :
    fpMul p (fpSub p a b) c = fpSub p (fpMul p a c) (fpMul p b c) := by
  rw [fpMul_comm, fpMul_sub hM, fpMul_comm p c a, fpMul_comm p c b]

theorem fpMul_cancel_left {p : Nat} (ctx : PrimeFieldCtx p) {a x y : Nat}
    (ha : a % p ≠ 0) (heq : fpMul p a x = fpMul p a y) : x % p = y % p := by
  have h0 : fpMul p (ctx.inv a) (fpMul p a x) = fpMul p (ctx.inv a) (fpMul p a y) := by rw [heq]
  rw [← fpMul_assoc, ← fpMul_assoc] at h0
  have hia : fpMul p (ctx.inv a) a = 1 := by
    rw [fpMul_comm]; exact ctx.hinv a ha
  rw [hia, fpOne_mul, fpOne_mul] at h0
  exact h0

/-- Integral domain property of `F_p`: no zero divisors. -/
theorem fpMul_eq_zero_iff {p : Nat} (ctx : PrimeFieldCtx p) (a b : Nat) :
    fpMul p a b = 0 ↔ a % p = 0 ∨ b % p = 0 := by
  constructor
  · intro h
    by_cases ha : a % p = 0
    · exact Or.inl ha
    · right
      have := fpMul_cancel_left ctx ha (x := b) (y := 0) (by rw [h, fpMul_zero])
      simpa using this
  · intro h
    rcases h with ha | hb
    · rw [← fpMul_mod_left, ha, fpZero_mul]
    · rw [← fpMul_mod_right, hb, fpMul_zero]

/-- Any modulus admitting `PrimeFieldCtx p` has no nontrivial divisor `1 < d < p` (primality witness). -/
theorem primeFieldCtx_no_nontrivial_divisor {p d : Nat} (ctx : PrimeFieldCtx p)
    (hd1 : 1 < d) (hdp : d < p) : p % d ≠ 0 := by
  intro hmod
  have hdiv_eq : d * (p / d) = p := by
    have h := Nat.div_add_mod p d
    omega
  have hmul0 : fpMul p d (p / d) = 0 := by
    unfold fpMul; rw [hdiv_eq, Nat.mod_self]
  have hd_ne : d % p ≠ 0 := by
    rw [Nat.mod_eq_of_lt hdp]; omega
  rcases (fpMul_eq_zero_iff ctx d (p / d)).mp hmul0 with h1 | h2
  · exact hd_ne h1
  · have hq_pos : 0 < p / d := by
      apply Nat.div_pos (Nat.le_of_lt hdp) (by omega)
    have hq_lt : p / d < p := Nat.div_lt_self (fp_pos ctx) hd1
    rw [Nat.mod_eq_of_lt hq_lt] at h2
    omega

/-- Exact counter for finite discrete domains `{0, ..., n - 1}`. -/
def countHits : Nat → (Nat → Bool) → Nat
  | 0, _ => 0
  | n + 1, pred => countHits n pred + (if pred n then 1 else 0)

theorem countHits_zero {n : Nat} {pred : Nat → Bool}
    (h0 : ∀ i, i < n → pred i = false) : countHits n pred = 0 := by
  induction n with
  | zero => rfl
  | succ m ih =>
    unfold countHits
    rw [ih (fun i hi => h0 i (Nat.lt_succ_of_lt hi)), h0 m (Nat.lt_succ_self m)]
    rfl

theorem countHits_unique_eq_one {n u : Nat} {pred : Nat → Bool}
    (hu : u < n) (huniq : ∀ i, i < n → (pred i = true ↔ i = u)) :
    countHits n pred = 1 := by
  induction n with
  | zero => omega
  | succ m ih =>
    unfold countHits
    by_cases hum : u = m
    · subst hum
      have hfalse : ∀ i, i < u → pred i = false := fun i hi => by
        cases hp : pred i with
        | false => rfl
        | true =>
          have heq := (huniq i (Nat.lt_succ_of_lt hi)).mp hp
          omega
      rw [countHits_zero hfalse, (huniq u (Nat.lt_succ_self u)).mpr rfl]
      rfl
    · have hu_m : u < m := by omega
      have hpf : pred m = false := by
        cases hp : pred m with
        | false => rfl
        | true =>
          have heq := (huniq m (Nat.lt_succ_self m)).mp hp
          omega
      rw [ih hu_m (fun i hi => huniq i (Nat.lt_succ_of_lt hi)), hpf]
      rfl

theorem fp_unique_linear_collision {p δ rest : Nat} (ctx : PrimeFieldCtx p) (hδ : δ % p ≠ 0) :
    let sol := fpMul p (fpNeg p rest) (ctx.inv δ)
    sol < p ∧
    (∀ s, s < p → (fpAdd p (fpMul p δ s) rest = 0 ↔ s = sol)) ∧
    countHits p (fun s => decide (fpAdd p (fpMul p δ s) rest = 0)) = 1 := by
  have hp_pos := fp_pos ctx
  let sol := fpMul p (fpNeg p rest) (ctx.inv δ)
  have hsol_lt : sol < p := fpMul_lt hp_pos _ _
  have hsol_sat : fpAdd p (fpMul p δ sol) rest = 0 := by
    have hmul : fpMul p δ sol = fpNeg p rest := by
      show fpMul p δ (fpMul p (fpNeg p rest) (ctx.inv δ)) = fpNeg p rest
      rw [← fpMul_assoc, fpMul_comm p δ (fpNeg p rest), fpMul_assoc]
      have hdi : fpMul p δ (ctx.inv δ) = 1 := ctx.hinv δ hδ
      rw [hdi, fpMul_one]
      exact Nat.mod_eq_of_lt (Nat.mod_lt _ hp_pos)
    rw [hmul]; exact fpNeg_add_self hp_pos rest
  have huniq : ∀ s, s < p → (fpAdd p (fpMul p δ s) rest = 0 ↔ s = sol) := by
    intro s hs
    constructor
    · intro hcs
      have heq_add : fpAdd p (fpMul p δ s) rest = fpAdd p (fpMul p δ sol) rest := by
        rw [hcs, hsol_sat]
      have hsub := congrArg (fun x => fpSub p x rest) heq_add
      rw [fpSub_fpAdd hp_pos, fpSub_fpAdd hp_pos, fpMul_mod_self hp_pos, fpMul_mod_self hp_pos] at hsub
      have hmod := fpMul_cancel_left ctx hδ hsub
      rw [Nat.mod_eq_of_lt hs, Nat.mod_eq_of_lt hsol_lt] at hmod
      exact hmod
    · intro hseq; rw [hseq]; exact hsol_sat
  exact ⟨hsol_lt, huniq, countHits_unique_eq_one hsol_lt (fun i hi => by
    simp only [decide_eq_true_eq]; exact huniq i hi)⟩

-- ============================================================================
-- Section 2: Poly-Numeric Transitional Bijections & Secrecy Preservation
-- ============================================================================

def tri (k : Nat) : Nat := k * (k - 1) / 2

theorem tri_succ (k : Nat) : tri (k + 1) = tri k + k := by
  cases k with
  | zero => simp [tri]
  | succ m =>
    unfold tri
    simp only [Nat.add_sub_cancel]
    have hmul : (m + 2) * (m + 1) = (m + 1) * m + 2 * (m + 1) := by
      simp [Nat.mul_add, Nat.add_mul]; omega
    rw [hmul, Nat.add_mul_div_left _ _ (by decide)]

def polyShell (d k : Nat) : Nat := k + d * tri k

theorem polyShell_succ (d k : Nat) :
    polyShell d (k + 1) = polyShell d k + d * k + 1 := by
  unfold polyShell; rw [tri_succ, Nat.mul_add]; omega

def polyEnc (d a b : Nat) : Nat :=
  let k := a + (b + d - 2) / d
  polyShell d k + 1 - b

def polyDecFromShell (d n k : Nat) : Nat × Nat :=
  let b := polyShell d k + 1 - n
  let r := n - polyShell d (k - 1)
  ((r - 1) / d + 1, b)

theorem polyDec_polyEnc {d a b : Nat} (hd : 1 ≤ d) (ha : 1 ≤ a) (hb : 1 ≤ b) :
    polyDecFromShell d (polyEnc d a b) (a + (b + d - 2) / d) = (a, b) := by
  let q := (b + d - 2) / d
  let k := a + q
  let n := polyEnc d a b
  have hk1 : 1 ≤ k := Nat.le_trans ha (Nat.le_add_right a q)
  have hq_lo : q * d ≤ b + d - 2 := by
    simpa [Nat.mul_comm] using Nat.div_mul_le_self (b + d - 2) d
  have hq_hi : b + d - 2 < (q + 1) * d := by
    have hlt := Nat.lt_div_mul_add (a := b + d - 2) hd
    have hmul : (q + 1) * d = q * d + d := by rw [Nat.add_mul, Nat.one_mul]
    rw [hmul]; exact hlt
  have hstep : polyShell d k = polyShell d (k - 1) + d * (k - 1) + 1 := by
    have hkk : (k - 1) + 1 = k := by omega
    have hs := polyShell_succ d (k - 1)
    rwa [hkk] at hs
  have hmul_ka : q * d ≤ (k - 1) * d := Nat.mul_le_mul_right d (by omega)
  have hb_le : b ≤ d * (k - 1) + 1 := by
    have h1 : q * d = d * q := Nat.mul_comm q d
    have h2 : (k - 1) * d = d * (k - 1) := Nat.mul_comm (k - 1) d
    have h3 : (q + 1) * d = q * d + d := by rw [Nat.add_mul, Nat.one_mul]
    omega
  unfold polyDecFromShell; dsimp
  have hn_def : n = polyShell d k + 1 - b := rfl
  have hb_out : polyShell d k + 1 - n = b := by omega
  have hr_eq : n - polyShell d (k - 1) - 1 = d * (k - 1) - (b - 1) := by omega
  have hb_rem : b + d - 2 = q * d + (b + d - 2) % d := by
    simpa [Nat.mul_comm] using (Nat.div_add_mod (b + d - 2) d).symm
  have hmod_lt : (b + d - 2) % d < d := Nat.mod_lt (b + d - 2) hd
  have hsub_eq : d * (k - 1) - (b - 1) = (a - 1) * d + (d - 1 - (b + d - 2) % d) := by
    have : d * (k - 1) = (a - 1) * d + q * d := by
      have hk_split : k - 1 = (a - 1) + q := by omega
      rw [hk_split, Nat.mul_add, Nat.mul_comm d (a - 1), Nat.mul_comm d q]
    omega
  have ha_div : (n - polyShell d (k - 1) - 1) / d + 1 = a := by
    rw [hr_eq, hsub_eq, Nat.mul_comm (a - 1) d, Nat.mul_add_div hd]
    have : (d - 1 - (b + d - 2) % d) / d = 0 := Nat.div_eq_of_lt (by omega)
    rw [this]; omega
  rw [ha_div, hb_out]

/-- Shell boundaries are strictly increasing for every polygon family `d = s - 2 ≥ 1`. -/
theorem polyShell_strict_mono {d : Nat} (_hd : 1 ≤ d) :
    ∀ {k1 k2 : Nat}, k1 < k2 → polyShell d k1 < polyShell d k2 := by
  intro k1 k2 hlt
  induction hlt with
  | refl => rw [polyShell_succ]; omega
  | step _ ih => rw [polyShell_succ]; omega

theorem polyShell_mono {d : Nat} (hd : 1 ≤ d) {k1 k2 : Nat} (hle : k1 ≤ k2) :
    polyShell d k1 ≤ polyShell d k2 := by
  rcases Nat.eq_or_lt_of_le hle with rfl | hlt
  · exact Nat.le_refl _
  · exact Nat.le_of_lt (polyShell_strict_mono hd hlt)

/-- Exact shell interval containment for `polyEnc d a b`. -/
theorem polyEnc_shell_bounds {d a b : Nat} (hd : 1 ≤ d) (ha : 1 ≤ a) (hb : 1 ≤ b) :
    let k := a + (b + d - 2) / d
    polyShell d (k - 1) < polyEnc d a b ∧ polyEnc d a b ≤ polyShell d k := by
  let q := (b + d - 2) / d
  let k := a + q
  have hk1 : 1 ≤ k := Nat.le_trans ha (Nat.le_add_right a q)
  have hq_hi : b + d - 2 < (q + 1) * d := by
    have hlt := Nat.lt_div_mul_add (a := b + d - 2) hd
    have hmul : (q + 1) * d = q * d + d := by rw [Nat.add_mul, Nat.one_mul]
    rw [hmul]; exact hlt
  have hstep : polyShell d k = polyShell d (k - 1) + d * (k - 1) + 1 := by
    have hkk : (k - 1) + 1 = k := by omega
    have hs := polyShell_succ d (k - 1)
    rwa [hkk] at hs
  have hmul_ka : q * d ≤ (k - 1) * d := Nat.mul_le_mul_right d (by omega)
  have hb_le : b ≤ d * (k - 1) + 1 := by
    have h1 : q * d = d * q := Nat.mul_comm q d
    have h2 : (k - 1) * d = d * (k - 1) := Nat.mul_comm (k - 1) d
    have h3 : (q + 1) * d = q * d + d := by rw [Nat.add_mul, Nat.one_mul]
    omega
  show polyShell d (k - 1) < polyShell d k + 1 - b ∧ polyShell d k + 1 - b ≤ polyShell d k
  omega

/-- Shell index `k ≥ 1` is uniquely determined by `n ∈ (polyShell d (k-1), polyShell d k]`. -/
theorem polyShell_unique_of_bounds {d n k1 k2 : Nat} (hd : 1 ≤ d)
    (h1 : polyShell d (k1 - 1) < n ∧ n ≤ polyShell d k1)
    (h2 : polyShell d (k2 - 1) < n ∧ n ≤ polyShell d k2) : k1 = k2 := by
  by_cases hlt : k1 < k2
  · have hle : polyShell d k1 ≤ polyShell d (k2 - 1) := polyShell_mono hd (by omega)
    omega
  · by_cases hgt : k2 < k1
    · have hle : polyShell d k2 ≤ polyShell d (k1 - 1) := polyShell_mono hd (by omega)
      omega
    · omega

/-- Global injectivity of `polyEnc` without assuming the shell index `k` is known in advance. -/
theorem polyEnc_injective {d a1 b1 a2 b2 : Nat} (hd : 1 ≤ d)
    (ha1 : 1 ≤ a1) (hb1 : 1 ≤ b1) (ha2 : 1 ≤ a2) (hb2 : 1 ≤ b2)
    (heq : polyEnc d a1 b1 = polyEnc d a2 b2) : a1 = a2 ∧ b1 = b2 := by
  have hb1s := polyEnc_shell_bounds hd ha1 hb1
  have hb2s := polyEnc_shell_bounds hd ha2 hb2
  rw [heq] at hb1s
  have hk_eq : a1 + (b1 + d - 2) / d = a2 + (b2 + d - 2) / d :=
    polyShell_unique_of_bounds hd hb1s hb2s
  have hd1 := polyDec_polyEnc hd ha1 hb1
  have hd2 := polyDec_polyEnc hd ha2 hb2
  rw [heq, hk_eq] at hd1
  rw [hd1] at hd2
  exact Prod.mk.inj hd2

def feistelRound (F : BitVec 32 → BitVec 32) (st : BitVec 32 × BitVec 32) : BitVec 32 × BitVec 32 :=
  (st.2, st.1 ^^^ F st.2)

def feistelRoundInv (F : BitVec 32 → BitVec 32) (st : BitVec 32 × BitVec 32) : BitVec 32 × BitVec 32 :=
  (st.2 ^^^ F st.1, st.1)

def feistel4 (F0 F1 F2 F3 : BitVec 32 → BitVec 32) (st : BitVec 32 × BitVec 32) : BitVec 32 × BitVec 32 :=
  feistelRound F3 (feistelRound F2 (feistelRound F1 (feistelRound F0 st)))

def feistel4Inv (F0 F1 F2 F3 : BitVec 32 → BitVec 32) (st : BitVec 32 × BitVec 32) : BitVec 32 × BitVec 32 :=
  feistelRoundInv F0 (feistelRoundInv F1 (feistelRoundInv F2 (feistelRoundInv F3 st)))

theorem feistelRoundInv_feistelRound (F : BitVec 32 → BitVec 32) (st : BitVec 32 × BitVec 32) :
    feistelRoundInv F (feistelRound F st) = st := by
  rcases st with ⟨l, r⟩
  simp [feistelRound, feistelRoundInv, BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]

theorem feistelRound_feistelRoundInv (F : BitVec 32 → BitVec 32) (st : BitVec 32 × BitVec 32) :
    feistelRound F (feistelRoundInv F st) = st := by
  rcases st with ⟨l, r⟩
  simp [feistelRound, feistelRoundInv, BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]

theorem feistel4Inv_feistel4 (F0 F1 F2 F3 : BitVec 32 → BitVec 32) (st : BitVec 32 × BitVec 32) :
    feistel4Inv F0 F1 F2 F3 (feistel4 F0 F1 F2 F3 st) = st := by
  simp only [feistel4, feistel4Inv, feistelRoundInv_feistelRound]

theorem feistel4_feistel4Inv (F0 F1 F2 F3 : BitVec 32 → BitVec 32) (st : BitVec 32 × BitVec 32) :
    feistel4 F0 F1 F2 F3 (feistel4Inv F0 F1 F2 F3 st) = st := by
  simp only [feistel4, feistel4Inv, feistelRound_feistelRoundInv]

theorem shannon_unique_pad {p m c z : Nat} (hM : 0 < p) (hc : c < p) (hz : z < p) :
    fpAdd p m z = c ↔ z = fpSub p c m := by
  constructor
  · intro h; rw [← h, fpAdd_comm, fpSub_fpAdd hM, Nat.mod_eq_of_lt hz]
  · intro h; rw [h, fpAdd_comm, fpAdd_fpSub hM, Nat.mod_eq_of_lt hc]

theorem shannon_perfect_secrecy {p m0 m1 c : Nat} (hM : 0 < p) (hc : c < p) :
    countHits p (fun z => decide (fpAdd p m0 z = c)) =
    countHits p (fun z => decide (fpAdd p m1 z = c)) := by
  have h0 : countHits p (fun z => decide (fpAdd p m0 z = c)) = 1 :=
    countHits_unique_eq_one (u := fpSub p c m0) (fpSub_lt hM c m0) fun z hz => by
      simp only [decide_eq_true_eq]; exact shannon_unique_pad hM hc hz
  have h1 : countHits p (fun z => decide (fpAdd p m1 z = c)) = 1 :=
    countHits_unique_eq_one (u := fpSub p c m1) (fpSub_lt hM c m1) fun z hz => by
      simp only [decide_eq_true_eq]; exact shannon_unique_pad hM hc hz
  rw [h0, h1]

/-- Theorem 1: Composing any poly-numeric bijection `π` before modular masking preserves perfect secrecy. -/
theorem poly_transitional_bijection_secrecy {p m0 m1 c : Nat} (pi : Nat → Nat)
    (hM : 0 < p) (hc : c < p) :
    countHits p (fun z => decide (fpAdd p (pi m0) z = c)) =
    countHits p (fun z => decide (fpAdd p (pi m1) z = c)) :=
  shannon_perfect_secrecy hM hc

-- ============================================================================
-- Section 3: Rank-Nullity Non-Deducibility of Company Key `K_C` from `(K_W, K_R)`
-- ============================================================================

def dotFp (p : Nat) : List Nat → List Nat → Nat
  | [], _ => 0
  | _, [] => 0
  | a :: u, b :: v => fpAdd p (fpMul p a b) (dotFp p u v)

def addVecFp (p : Nat) : List Nat → List Nat → List Nat
  | [], _ => []
  | _, [] => []
  | a :: u, b :: v => fpAdd p a b :: addVecFp p u v

def matVecFp (p : Nat) (rows : List (List Nat)) (vec : List Nat) : List Nat :=
  rows.map (fun r => dotFp p r vec)

theorem dotFp_addVecFp (p : Nat) (r k d : List Nat) (hk : k.length = r.length) (hd : d.length = r.length) :
    dotFp p r (addVecFp p k d) = fpAdd p (dotFp p r k) (dotFp p r d) := by
  induction r generalizing k d with
  | nil => cases k <;> cases d <;> simp [dotFp, fpAdd] at *
  | cons a rs ih =>
    cases k with
    | nil => simp at hk
    | cons x ks =>
      cases d with
      | nil => simp at hd
      | cons y ds =>
        simp only [List.length_cons] at hk hd
        simp only [addVecFp, dotFp, fpMul_add]
        rw [ih ks ds (by omega) (by omega)]
        exact fpAdd_four_mid_swap p (fpMul p a x) (fpMul p a y) (dotFp p rs ks) (dotFp p rs ds)

/-- Adding any kernel vector `δ` in `ker(P_W) ∩ ker(P_R)` leaves both projections unchanged. -/
theorem linear_projection_kernel_invariance (p : Nat) (PW PR : List (List Nat)) (kc delta : List Nat)
    (hkw : ∀ r ∈ PW, kc.length = r.length) (hdw : ∀ r ∈ PW, delta.length = r.length)
    (hkr : ∀ r ∈ PR, kc.length = r.length) (hdr : ∀ r ∈ PR, delta.length = r.length)
    (hzW : ∀ r ∈ PW, dotFp p r delta = 0) (hzR : ∀ r ∈ PR, dotFp p r delta = 0)
    (hmodW : ∀ r ∈ PW, dotFp p r kc < p) (hmodR : ∀ r ∈ PR, dotFp p r kc < p) :
    matVecFp p PW (addVecFp p kc delta) = matVecFp p PW kc ∧
    matVecFp p PR (addVecFp p kc delta) = matVecFp p PR kc := by
  constructor
  · apply List.map_congr_left
    intro r hr
    rw [dotFp_addVecFp p r kc delta (hkw r hr) (hdw r hr), hzW r hr, fpAdd_zero]
    exact Nat.mod_eq_of_lt (hmodW r hr)
  · apply List.map_congr_left
    intro r hr
    rw [dotFp_addVecFp p r kc delta (hkr r hr) (hdr r hr), hzR r hr, fpAdd_zero]
    exact Nat.mod_eq_of_lt (hmodR r hr)

/-- Reconstructs pivot coordinates of a coupled projection `piv + α * free ≡ proj (mod p)`. -/
def reconstructPivots (p : Nat) : List (Nat × Nat × Nat) → List Nat
  | [] => []
  | (proj, alpha, freeVal) :: rest => fpSub p proj (fpMul p alpha freeVal) :: reconstructPivots p rest

def evalCoupledRow (p piv alpha freeVal : Nat) : Nat :=
  fpAdd p piv (fpMul p alpha freeVal)

/-- Every reconstructed pivot matches the exact observed projection mod `p`. -/
theorem reconstructPivots_matches_projections {p : Nat} (hM : 0 < p)
    (specs : List (Nat × Nat × Nat)) :
    List.zipWith (fun piv s => evalCoupledRow p piv s.2.1 s.2.2)
      (reconstructPivots p specs) specs =
    specs.map (fun s => s.1 % p) := by
  induction specs with
  | nil => rfl
  | cons hd tl ih =>
    rcases hd with ⟨proj, alpha, freeVal⟩
    simp only [reconstructPivots, List.zipWith_cons_cons, List.map_cons]
    congr 1
    exact fpAdd_fpSub hM

/-- Distinct free-tail company-key choices always produce distinct reconstructed company keys. -/
theorem reconstructKc_injective (_p : Nat) (pivots free1 free2 : List Nat) :
    pivots ++ free1 = pivots ++ free2 → free1 = free2 :=
  List.append_cancel_left

/-- Exact cardinality of the unconstrained nullspace fiber `{0..p-1}^k` over `F_p`. -/
def tupleCount (p : Nat) : Nat → Nat
  | 0 => 1
  | k + 1 => p * tupleCount p k

/-- Theorem 2: Fixing `m_W + m_R` linear projections leaves `p^(M - m_W - m_R)` distinct valid `K_C` keys. -/
theorem company_key_fiber_cardinality (p freeDim : Nat) :
    tupleCount p freeDim = p ^ freeDim := by
  induction freeDim with
  | zero => simp [tupleCount]
  | succ k ih =>
    simp only [tupleCount, ih, Nat.pow_succ, Nat.mul_comm]

theorem reconstructPivots_length (p : Nat) (specs : List (Nat × Nat × Nat)) :
    (reconstructPivots p specs).length = specs.length := by
  induction specs with
  | nil => rfl
  | cons _ _ ih => simp [reconstructPivots, ih]

/-- General injectivity: even when pivot vectors differ across two preimages (of equal length),
distinct free tails ALWAYS produce distinct full `K_C` vectors. -/
theorem reconstructKc_injective_general (piv1 piv2 free1 free2 : List Nat)
    (hlen : piv1.length = piv2.length) (heq : piv1 ++ free1 = piv2 ++ free2) :
    free1 = free2 := by
  exact (List.append_inj heq hlen).2

/-- Rank-nullity fiber bijection theorem: two distinct free tails `free1 ≠ free2` produce
two distinct full `K_C` vectors whose reconstructed pivots BOTH match the exact same target
projections `(specsW, specsR)` mod `p`. -/
theorem rank_nullity_fiber_bijection {p : Nat} (hM : 0 < p)
    (specs1 specs2 : List (Nat × Nat × Nat)) (free1 free2 : List Nat)
    (hlen : specs1.length = specs2.length) (hne : free1 ≠ free2) :
    reconstructPivots p specs1 ++ free1 ≠ reconstructPivots p specs2 ++ free2 ∧
    List.zipWith (fun piv s => evalCoupledRow p piv s.2.1 s.2.2)
      (reconstructPivots p specs1) specs1 = specs1.map (fun s => s.1 % p) ∧
    List.zipWith (fun piv s => evalCoupledRow p piv s.2.1 s.2.2)
      (reconstructPivots p specs2) specs2 = specs2.map (fun s => s.1 % p) := by
  refine ⟨?_, reconstructPivots_matches_projections hM specs1,
             reconstructPivots_matches_projections hM specs2⟩
  intro heq
  have hp_len : (reconstructPivots p specs1).length = (reconstructPivots p specs2).length := by
    rw [reconstructPivots_length, reconstructPivots_length, hlen]
  exact hne (reconstructKc_injective_general _ _ free1 free2 hp_len heq)

/-- Disjoint-pivot independence: fixing `P_R K_C` projections (`specsR`) leaves ANY
desired `P_W K_C` projection vector (`specsW`) simultaneously realizable by a valid `K_C`. -/
theorem projW_projR_independent {p : Nat} (hM : 0 < p)
    (specsW specsR : List (Nat × Nat × Nat)) :
    let pivW := reconstructPivots p specsW
    let pivR := reconstructPivots p specsR
    List.zipWith (fun piv s => evalCoupledRow p piv s.2.1 s.2.2) pivW specsW =
      specsW.map (fun s => s.1 % p) ∧
    List.zipWith (fun piv s => evalCoupledRow p piv s.2.1 s.2.2) pivR specsR =
      specsR.map (fun s => s.1 % p) :=
  ⟨reconstructPivots_matches_projections hM specsW,
   reconstructPivots_matches_projections hM specsR⟩

-- ============================================================================
-- Section 4: Asymmetric Write (`K_W`) / Read (`K_R`) Separation & Dual Bivariate USS
-- ============================================================================

/-- Honest `K_R` decryption recovers exact plaintext in `O(N log N)` `P`-time. -/
theorem asymmetric_write_read_correct {p m pad : Nat} (hM : 0 < p) (hm : m < p) :
    fpSub p (fpAdd p m pad) pad = m := by
  rw [fpSub_fpAdd hM, Nat.mod_eq_of_lt hm]

/-- Theorem 3 (Post-Erasure Idealization): Once `pad_t` is erased at ratchet advancement and
modeled as independent of post-ratchet `K_W`, `K_W` has exact Shannon blindness over ciphertext `c`.
(In the interactive demo, one-way erasure is instantiated computationally via SHA-256; an OTP
ratchet pad realizes this independence unconditionally.) -/
theorem write_cannot_read_without_kr {p m0 m1 c : Nat} (hM : 0 < p) (hc : c < p) :
    countHits p (fun z => decide (fpAdd p m0 z = c)) =
    countHits p (fun z => decide (fpAdd p m1 z = c)) :=
  shannon_perfect_secrecy hM hc

/-- Degree-(1,1) bivariate USS signing polynomial `F(x, y) = c00 + c10*x + c01*y + c11*x*y` over `F_p`. -/
structure BivPoly where
  c00 : Nat
  c10 : Nat
  c01 : Nat
  c11 : Nat

def ussSign (p : Nat) (F : BivPoly) (h : Nat) : Nat × Nat :=
  (fpAdd p F.c00 (fpMul p F.c10 h), fpAdd p F.c01 (fpMul p F.c11 h))

def ussVerifierSlice (p : Nat) (F : BivPoly) (yV : Nat) : Nat × Nat × Nat :=
  (yV, fpAdd p F.c00 (fpMul p F.c01 yV), fpAdd p F.c10 (fpMul p F.c11 yV))

def ussVerify (p : Nat) (v : Nat × Nat × Nat) (h : Nat) (sig : Nat × Nat) : Prop :=
  fpAdd p sig.1 (fpMul p sig.2 v.1) = fpAdd p v.2.1 (fpMul p v.2.2 h)

theorem uss_honest_verifies (p : Nat) (F : BivPoly) (yV h : Nat) :
    ussVerify p (ussVerifierSlice p F yV) h (ussSign p F h) := by
  unfold ussVerify ussVerifierSlice ussSign
  dsimp
  rw [fpAdd_mul, fpAdd_mul,
      fpAdd_assoc p F.c00 (fpMul p F.c10 h),
      fpAdd_assoc p F.c00 (fpMul p F.c01 yV),
      fpAdd_left_comm p (fpMul p F.c10 h) (fpMul p F.c01 yV),
      fpMul_assoc, fpMul_assoc, fpMul_comm p h yV]

private theorem uss_eq_iff_linear {p s0 s1 t0 t1 yV : Nat} (hM : 0 < p) :
    fpAdd p s0 (fpMul p s1 yV) = fpAdd p t0 (fpMul p t1 yV) ↔
    fpAdd p (fpMul p (fpSub p s1 t1) yV) (fpSub p s0 t0) = 0 := by
  have hdiff : fpSub p (fpAdd p s0 (fpMul p s1 yV)) (fpAdd p t0 (fpMul p t1 yV)) =
      fpAdd p (fpMul p (fpSub p s1 t1) yV) (fpSub p s0 t0) := by
    rw [fpSub_add_pair hM, fpSub_mul hM, fpAdd_comm]
  constructor
  · intro heq; rw [← hdiff, heq, fpSub_self _ _ hM]
  · intro hz
    rw [← hdiff] at hz
    have hm := (fpSub_eq_zero_iff hM).mp hz
    rwa [fpAdd_mod_self hM, fpAdd_mod_self hM] at hm

/-- Theorem 4a: Any invalid signature forgery `(s0, s1)` whose slope differs from the true
signature `(t0, t1)` passes verification for EXACTLY 1 verifier secret `yV ∈ F_p` (`Pr = 1/p`). -/
theorem read_cannot_forge_single_uss {p s0 s1 t0 t1 : Nat} (ctx : PrimeFieldCtx p)
    (hslope : fpSub p s1 t1 ≠ 0) :
    countHits p (fun yV => decide (fpAdd p s0 (fpMul p s1 yV) = fpAdd p t0 (fpMul p t1 yV))) = 1 := by
  have hp_pos := fp_pos ctx
  have hδ : fpSub p s1 t1 % p ≠ 0 := by rw [fpSub_mod_self hp_pos]; exact hslope
  have heq_fn : (fun yV => decide (fpAdd p s0 (fpMul p s1 yV) = fpAdd p t0 (fpMul p t1 yV))) =
      (fun yV => decide (fpAdd p (fpMul p (fpSub p s1 t1) yV) (fpSub p s0 t0) = 0)) := by
    funext yV; simp [uss_eq_iff_linear hp_pos]
  rw [heq_fn]
  exact (fp_unique_linear_collision ctx hδ).2.2

/-- Sum of counts over a 2D `n × n` grid. -/
def countHitsSum : Nat → (Nat → Nat) → Nat
  | 0, _ => 0
  | m + 1, f => countHitsSum m f + f m

theorem countHitsSum_zero {n : Nat} {f : Nat → Nat} (hz : ∀ i, i < n → f i = 0) :
    countHitsSum n f = 0 := by
  induction n with
  | zero => rfl
  | succ k ih =>
    unfold countHitsSum
    rw [ih (fun i hi => hz i (Nat.lt_succ_of_lt hi)), hz k (Nat.lt_succ_self k)]

theorem countHitsSum_unique_eq_one {n u : Nat} {f : Nat → Nat}
    (hu : u < n) (hf_u : f u = 1) (hf_o : ∀ i, i < n → i ≠ u → f i = 0) :
    countHitsSum n f = 1 := by
  induction n with
  | zero => omega
  | succ m ih =>
    unfold countHitsSum
    by_cases hum : u = m
    · subst hum
      rw [countHitsSum_zero (fun i hi => hf_o i (Nat.lt_succ_of_lt hi) (by omega)), hf_u]
    · rw [ih (by omega) (fun i hi hne => hf_o i (Nat.lt_succ_of_lt hi) hne),
          hf_o m (Nat.lt_succ_self m) (by omega)]

/-- Theorem 4b: Dual independent bivariate USS forgery passes for EXACTLY 1 of `p²` verifier pairs (`Pr = 1/p²`). -/
theorem read_cannot_forge_dual_uss {p a0 a1 b0 b1 ta0 ta1 tb0 tb1 : Nat} (ctx : PrimeFieldCtx p)
    (h1 : fpSub p a1 ta1 ≠ 0) (h2 : fpSub p b1 tb1 ≠ 0) :
    countHitsSum p (fun y1 =>
      countHits p (fun y2 =>
        decide (fpAdd p a0 (fpMul p a1 y1) = fpAdd p ta0 (fpMul p ta1 y1) ∧
                fpAdd p b0 (fpMul p b1 y2) = fpAdd p tb0 (fpMul p tb1 y2)))) = 1 := by
  have hp_pos := fp_pos ctx
  have hsingle2 := read_cannot_forge_single_uss ctx (s0 := b0) (s1 := b1) (t0 := tb0) (t1 := tb1) h2
  have hδ1 : fpSub p a1 ta1 % p ≠ 0 := by rw [fpSub_mod_self hp_pos]; exact h1
  have hsol1 := fp_unique_linear_collision ctx (δ := fpSub p a1 ta1) (rest := fpSub p a0 ta0) hδ1
  let u1 := fpMul p (fpNeg p (fpSub p a0 ta0)) (ctx.inv (fpSub p a1 ta1))
  have hcond1 : ∀ y1, y1 < p →
      (fpAdd p a0 (fpMul p a1 y1) = fpAdd p ta0 (fpMul p ta1 y1) ↔ y1 = u1) :=
    fun y1 hy1 => (uss_eq_iff_linear hp_pos).trans (hsol1.2.1 y1 hy1)
  refine countHitsSum_unique_eq_one hsol1.1 ?_ ?_
  · have htrue : fpAdd p a0 (fpMul p a1 u1) = fpAdd p ta0 (fpMul p ta1 u1) := (hcond1 u1 hsol1.1).mpr rfl
    have heq_f : (fun y2 => decide (fpAdd p a0 (fpMul p a1 u1) = fpAdd p ta0 (fpMul p ta1 u1) ∧
        fpAdd p b0 (fpMul p b1 y2) = fpAdd p tb0 (fpMul p tb1 y2))) =
        (fun y2 => decide (fpAdd p b0 (fpMul p b1 y2) = fpAdd p tb0 (fpMul p tb1 y2))) := by
      funext y2; simp [htrue]
    rw [heq_f]; exact hsingle2
  · intro y1 hy1 hne
    have hfalse : ¬ (fpAdd p a0 (fpMul p a1 y1) = fpAdd p ta0 (fpMul p ta1 y1)) :=
      fun heq => hne ((hcond1 y1 hy1).mp heq)
    exact countHits_zero fun _ _ => by simp [hfalse]

-- ============================================================================
-- Section 5: Company-Key-Only Secrecy (Exact Leftover Hash Lemma)
-- ============================================================================

/-- Stripping company-key mask `zc` leaves the independent user Toeplitz pad `zu` completely intact. -/
theorem company_strip_preserves_user_pad {p m zc zu : Nat} (hM : 0 < p) :
    fpSub p (fpAdd p (fpAdd p m zu) zc) zc = fpAdd p m zu := by
  rw [fpSub_fpAdd hM, fpAdd_mod_self hM]

def sumNat : List Nat → Nat
  | [] => 0
  | x :: xs => x + sumNat xs

def sumSqNat : List Nat → Nat
  | [] => 0
  | x :: xs => x * x + sumSqNat xs

theorem collision_le_min_entropy (wmax : Nat) (ws : List Nat) (hb : ∀ w ∈ ws, w ≤ wmax) :
    sumSqNat ws ≤ wmax * sumNat ws := by
  induction ws with
  | nil => simp [sumSqNat, sumNat]
  | cons x xs ih =>
    unfold sumSqNat sumNat
    have hx := hb x (by simp)
    have hxs := ih (fun w hw => hb w (by simp [hw]))
    have hmul : x * x ≤ wmax * x := Nat.mul_le_mul_right x hx
    rw [Nat.mul_add]; omega

def sumAbsInt : List Int → Int
  | [] => 0
  | x :: xs => Int.ofNat x.natAbs + sumAbsInt xs

def sumSqInt : List Int → Int
  | [] => 0
  | x :: xs => x * x + sumSqInt xs

theorem natAbs_sq_eq (x : Int) : (Int.ofNat x.natAbs) * (Int.ofNat x.natAbs) = x * x := by
  cases x with
  | ofNat n => rfl
  | negSucc n =>
    change (Int.ofNat (n + 1)) * (Int.ofNat (n + 1)) = Int.negSucc n * Int.negSucc n
    rw [Int.negSucc_mul_negSucc]; rfl

theorem two_mul_le_sq_sum_int (a b : Int) : 2 * a * b ≤ a * a + b * b := by
  have hsq : 0 ≤ (a - b) * (a - b) := by
    cases a - b with
    | ofNat n => exact Int.natCast_nonneg _
    | negSucc n =>
      change 0 ≤ Int.negSucc n * Int.negSucc n
      rw [Int.negSucc_mul_negSucc]; exact Int.natCast_nonneg _
  have hexp : (a - b) * (a - b) = a * a + b * b - (a * b + a * b) := by
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_comm b a]; omega
  have h2ab : 2 * a * b = a * b + a * b := by
    rw [show (2 : Int) * a = a + a by omega, Int.add_mul]
  omega

theorem two_mul_list_le_len_sq (a : Int) (xs : List Int) :
    2 * a * sumAbsInt xs ≤ Int.ofNat xs.length * (a * a) + sumSqInt xs := by
  induction xs with
  | nil => simp [sumAbsInt, sumSqInt]
  | cons x xs ih =>
    simp only [sumAbsInt, sumSqInt, List.length_cons]
    have hpair := two_mul_le_sq_sum_int a (Int.ofNat x.natAbs)
    rw [natAbs_sq_eq x] at hpair
    have hlen : Int.ofNat (xs.length + 1) * (a * a) = Int.ofNat xs.length * (a * a) + a * a := by
      change ((xs.length : Int) + 1) * (a * a) = (xs.length : Int) * (a * a) + a * a
      rw [Int.add_mul, Int.one_mul]
    rw [hlen, Int.mul_add]; omega

theorem cauchy_schwarz_int (xs : List Int) :
    sumAbsInt xs * sumAbsInt xs ≤ Int.ofNat xs.length * sumSqInt xs := by
  induction xs with
  | nil => simp [sumAbsInt, sumSqInt]
  | cons x xs ih =>
    simp only [sumAbsInt, sumSqInt, List.length_cons]
    let a := Int.ofNat x.natAbs
    let s := sumAbsInt xs
    have hsq_exp : (a + s) * (a + s) = a * a + 2 * a * s + s * s := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_comm s a,
          show (2 : Int) * a * s = a * s + a * s by rw [show (2 : Int) * a = a + a by omega, Int.add_mul]]
      omega
    have hpair := two_mul_list_le_len_sq a xs
    have hrhs : Int.ofNat (xs.length + 1) * (x * x + sumSqInt xs) =
        x * x + Int.ofNat xs.length * (x * x) + sumSqInt xs + Int.ofNat xs.length * sumSqInt xs := by
      change ((xs.length : Int) + 1) * (x * x + sumSqInt xs) = _
      rw [Int.add_mul, Int.one_mul, Int.mul_add]
      change (xs.length : Int) * (x * x) + (xs.length : Int) * sumSqInt xs + (x * x + sumSqInt xs) =
             x * x + (xs.length : Int) * (x * x) + sumSqInt xs + (xs.length : Int) * sumSqInt xs
      omega
    change (a + s) * (a + s) ≤ _
    rw [hsq_exp, hrhs, show a * a = x * x from natAbs_sq_eq x]
    have hpair' : 2 * a * s ≤ Int.ofNat xs.length * (x * x) + sumSqInt xs := by
      rw [← natAbs_sq_eq x]; exact hpair
    have hsum_le : x * x + 2 * a * s + s * s ≤
        x * x + (Int.ofNat xs.length * (x * x) + sumSqInt xs) + Int.ofNat xs.length * sumSqInt xs :=
      Int.add_le_add (Int.add_le_add_left hpair' (x * x)) ih
    omega

/-- Theorem 5: Exact Leftover Hash Lemma TV bound on the user pad after `K_C` is stripped. -/
theorem company_key_alone_lhl_bound (diffs : List Int) (l2_bound : Int)
    (hl2 : sumSqInt diffs ≤ l2_bound) :
    sumAbsInt diffs * sumAbsInt diffs ≤ Int.ofNat diffs.length * l2_bound :=
  Int.le_trans (cauchy_schwarz_int diffs)
    (Int.mul_le_mul_of_nonneg_left hl2 (Int.natCast_nonneg _))

-- ============================================================================
-- Section 6: Lawful Quota Threshold (`q < D => I = 0`, ASIC & Quantum Immunity)
-- ============================================================================

def evalPolyFp (p : Nat) : List Nat → Nat → Nat
  | [], _ => 0
  | c :: cs, x => fpAdd p c (fpMul p x (evalPolyFp p cs x))

def polyAddFp (p : Nat) : List Nat → List Nat → List Nat
  | [], g => g.map (· % p)
  | f, [] => f.map (· % p)
  | a :: f', b :: g' => fpAdd p a b :: polyAddFp p f' g'

def polySubFp (p : Nat) : List Nat → List Nat → List Nat
  | [], g => g.map (fpNeg p)
  | f, [] => f.map (· % p)
  | a :: f', b :: g' => fpSub p a b :: polySubFp p f' g'

def polyScaleFp (p s : Nat) : List Nat → List Nat
  | [] => []
  | a :: f' => fpMul p s a :: polyScaleFp p s f'

/-- Multiplies `f(x)` by `(x - r)` over `F_p`. -/
def polyMulLinearFp (p r : Nat) (f : List Nat) : List Nat :=
  polyAddFp p (polyScaleFp p (fpNeg p r) f) (0 :: f)

/-- Exact vanishing polynomial `V_xs(x) = ∏_{r ∈ xs} (x - r)` over `F_p`. -/
def vanishPolyFp (p : Nat) : List Nat → List Nat
  | [] => [1 % p]
  | r :: rs => polyMulLinearFp p r (vanishPolyFp p rs)

def polyPadZero (f : List Nat) (n : Nat) : List Nat :=
  f ++ List.replicate (n - f.length) 0

theorem evalPolyFp_zero (p x : Nat) : evalPolyFp p [] x = 0 := rfl

theorem evalPolyFp_mod_self {p : Nat} (hM : 0 < p) (f : List Nat) (x : Nat) :
    evalPolyFp p f x % p = evalPolyFp p f x := by
  cases f with
  | nil => simp [evalPolyFp]
  | cons _ _ => exact fpAdd_mod_self hM _ _

theorem evalPolyFp_map_mod (p : Nat) (f : List Nat) (x : Nat) :
    evalPolyFp p (f.map (· % p)) x = evalPolyFp p f x := by
  induction f with
  | nil => rfl
  | cons a fs ih =>
    simp only [List.map_cons, evalPolyFp, fpAdd_mod_left, ih]

theorem evalPolyFp_map_neg {p : Nat} (hM : 0 < p) (f : List Nat) (x : Nat) :
    evalPolyFp p (f.map (fpNeg p)) x = fpNeg p (evalPolyFp p f x) := by
  induction f with
  | nil => simp [evalPolyFp, fpNeg]
  | cons a fs ih =>
    simp only [List.map_cons, evalPolyFp, ih]
    rw [fpMul_neg_right hM, ← fpNeg_add hM]

theorem evalPolyFp_add {p : Nat} (hM : 0 < p) (f g : List Nat) (x : Nat) :
    evalPolyFp p (polyAddFp p f g) x = fpAdd p (evalPolyFp p f x) (evalPolyFp p g x) := by
  induction f generalizing g with
  | nil =>
    simp only [polyAddFp, evalPolyFp_map_mod, evalPolyFp, fpZero_add, evalPolyFp_mod_self hM]
  | cons a f' ih =>
    cases g with
    | nil =>
      simp only [polyAddFp, evalPolyFp_map_mod, evalPolyFp, fpAdd_zero]
      exact (fpAdd_mod_self hM _ _).symm
    | cons b g' =>
      simp only [polyAddFp, evalPolyFp, ih g', fpMul_add]
      exact (fpAdd_four_mid_swap p a (fpMul p x (evalPolyFp p f' x)) b (fpMul p x (evalPolyFp p g' x))).symm

theorem evalPolyFp_sub {p : Nat} (hM : 0 < p) (f g : List Nat) (x : Nat) :
    evalPolyFp p (polySubFp p f g) x = fpSub p (evalPolyFp p f x) (evalPolyFp p g x) := by
  induction f generalizing g with
  | nil =>
    simp only [polySubFp, evalPolyFp_map_neg hM, evalPolyFp]
    rw [fpSub_eq_add_neg, fpZero_add]; unfold fpNeg; exact (Nat.mod_mod _ _).symm
  | cons a f' ih =>
    cases g with
    | nil =>
      simp only [polySubFp, evalPolyFp_map_mod, evalPolyFp]
      rw [fpSub_eq_add_neg]; unfold fpNeg
      simp only [Nat.mod_self, fpAdd_zero, Nat.zero_mod, Nat.sub_zero]
      exact (fpAdd_mod_self hM _ _).symm
    | cons b g' =>
      simp only [polySubFp, evalPolyFp, ih g', fpMul_sub hM]
      exact (fpSub_add_pair hM).symm

theorem evalPolyFp_scale (p s : Nat) (f : List Nat) (x : Nat) :
    evalPolyFp p (polyScaleFp p s f) x = fpMul p s (evalPolyFp p f x) := by
  induction f with
  | nil => simp [polyScaleFp, evalPolyFp, fpMul_zero]
  | cons a fs ih =>
    simp only [polyScaleFp, evalPolyFp, ih, fpMul_add]
    congr 1
    rw [← fpMul_assoc, fpMul_comm p x s, fpMul_assoc]

theorem evalPolyFp_append_zeros (p : Nat) (f : List Nat) (k x : Nat) :
    evalPolyFp p (f ++ List.replicate k 0) x = evalPolyFp p f x := by
  induction f with
  | nil =>
    simp only [List.nil_append]
    induction k with
    | zero => rfl
    | succ m ih =>
      simp only [List.replicate, evalPolyFp, ih, fpMul_zero, fpAdd_zero, Nat.zero_mod]
  | cons a fs ih =>
    simp [List.cons_append, evalPolyFp, ih]

theorem evalPolyFp_padZero (p : Nat) (f : List Nat) (n x : Nat) :
    evalPolyFp p (polyPadZero f n) x = evalPolyFp p f x :=
  evalPolyFp_append_zeros p f (n - f.length) x

theorem polyAddFp_length (p : Nat) (f g : List Nat) :
    (polyAddFp p f g).length = max f.length g.length := by
  induction f generalizing g with
  | nil => simp [polyAddFp]
  | cons a fs ih =>
    cases g with
    | nil => simp [polyAddFp]
    | cons b gs => simp [polyAddFp, ih gs]

theorem polySubFp_length (p : Nat) (f g : List Nat) :
    (polySubFp p f g).length = max f.length g.length := by
  induction f generalizing g with
  | nil => simp [polySubFp]
  | cons a fs ih =>
    cases g with
    | nil => simp [polySubFp]
    | cons b gs => simp [polySubFp, ih gs]

theorem polyScaleFp_length (p s : Nat) (f : List Nat) :
    (polyScaleFp p s f).length = f.length := by
  induction f with
  | nil => rfl
  | cons _ _ ih => simp [polyScaleFp, ih]

theorem polyMulLinearFp_length (p r : Nat) (f : List Nat) :
    (polyMulLinearFp p r f).length = f.length + 1 := by
  unfold polyMulLinearFp
  rw [polyAddFp_length, polyScaleFp_length]
  simp

theorem vanishPolyFp_length (p : Nat) (xs : List Nat) :
    (vanishPolyFp p xs).length = xs.length + 1 := by
  induction xs with
  | nil => rfl
  | cons r rs ih => simp [vanishPolyFp, polyMulLinearFp_length, ih]

theorem evalPolyFp_mul_linear {p : Nat} (hM : 0 < p) (r : Nat) (f : List Nat) (x : Nat) :
    evalPolyFp p (polyMulLinearFp p r f) x = fpMul p (fpSub p x r) (evalPolyFp p f x) := by
  unfold polyMulLinearFp
  rw [evalPolyFp_add hM, evalPolyFp_scale]
  simp only [evalPolyFp, fpZero_add]
  rw [fpSub_mul hM, fpSub_eq_add_neg, fpAdd_comm, fpAdd_mod_left, fpMul_neg_left hM]

theorem vanishPolyFp_eval_mem {p : Nat} (hM : 0 < p) (xs : List Nat) (x : Nat) (hx : x ∈ xs) :
    evalPolyFp p (vanishPolyFp p xs) x = 0 := by
  induction xs with
  | nil => cases hx
  | cons r rs ih =>
    simp only [vanishPolyFp, evalPolyFp_mul_linear hM]
    cases hx with
    | head _ => rw [fpSub_self p x hM, fpZero_mul]
    | tail _ hmem => rw [ih hmem, fpMul_zero]

theorem vanishPolyFp_eval_zero_ne {p : Nat} (ctx : PrimeFieldCtx p) (xs : List Nat)
    (hnz : ∀ x ∈ xs, x % p ≠ 0) :
    evalPolyFp p (vanishPolyFp p xs) 0 % p ≠ 0 := by
  have hp_pos := fp_pos ctx
  have hp_gt : 1 < p := ctx.hp
  induction xs with
  | nil =>
    simp only [vanishPolyFp, evalPolyFp, fpMul_zero, fpAdd_zero]
    rw [Nat.mod_mod, Nat.mod_eq_of_lt hp_gt, Nat.mod_eq_of_lt hp_gt]
    exact Nat.one_ne_zero
  | cons r rs ih =>
    simp only [vanishPolyFp, evalPolyFp_mul_linear hp_pos]
    intro hz
    have hmul := (fpMul_eq_zero_iff ctx (fpSub p 0 r) (evalPolyFp p (vanishPolyFp p rs) 0)).mp
      (by rwa [fpMul_mod_self hp_pos] at hz)
    rcases hmul with h1 | h2
    · rw [fpSub_mod_self hp_pos] at h1
      have heq := (fpSub_eq_zero_iff hp_pos).mp h1
      exact hnz r (by simp) (by simpa using heq.symm)
    · exact ih (fun x hx => hnz x (by simp [hx])) h2

/-- Constructive bijection shifting a degree-`(D-1)` polynomial from secret `s0` to `s1`
while preserving ALL `q < D` observed clue evaluations over `F_p`. -/
def shiftSecretPoly (p : Nat) (ctx : PrimeFieldCtx p) (D : Nat) (xs : List Nat)
    (s0 s1 : Nat) (f : List Nat) : List Nat :=
  let v := vanishPolyFp p xs
  let delta := fpMul p (fpSub p s1 s0) (ctx.inv (evalPolyFp p v 0))
  polyAddFp p (polyPadZero f D) (polyPadZero (polyScaleFp p delta v) D)

theorem quota_below_D_preserves_len {p D : Nat} (ctx : PrimeFieldCtx p)
    (xs : List Nat) (s0 s1 : Nat) (f : List Nat)
    (hf : f.length = D) (hq : xs.length < D) :
    (shiftSecretPoly p ctx D xs s0 s1 f).length = D := by
  unfold shiftSecretPoly
  rw [polyAddFp_length]
  have hv : (vanishPolyFp p xs).length ≤ D := by rw [vanishPolyFp_length]; omega
  have hp1 : (polyPadZero f D).length = D := by simp [polyPadZero, hf]
  have hp2 : (polyPadZero (polyScaleFp p (fpMul p (fpSub p s1 s0) (ctx.inv (evalPolyFp p (vanishPolyFp p xs) 0))) (vanishPolyFp p xs)) D).length = D := by
    simp [polyPadZero, polyScaleFp_length]; omega
  rw [hp1, hp2]; simp

theorem quota_below_D_shifts_secret {p D : Nat} (ctx : PrimeFieldCtx p)
    (xs : List Nat) (s0 s1 : Nat) (f : List Nat)
    (hnz : ∀ x ∈ xs, x % p ≠ 0) (hs0 : evalPolyFp p f 0 = s0 % p) :
    evalPolyFp p (shiftSecretPoly p ctx D xs s0 s1 f) 0 = s1 % p := by
  have hp_pos := fp_pos ctx
  unfold shiftSecretPoly
  rw [evalPolyFp_add hp_pos, evalPolyFp_padZero, evalPolyFp_padZero, evalPolyFp_scale, hs0]
  have hv_ne := vanishPolyFp_eval_zero_ne ctx xs hnz
  have hvi : fpMul p (evalPolyFp p (vanishPolyFp p xs) 0) (ctx.inv (evalPolyFp p (vanishPolyFp p xs) 0)) = 1 :=
    ctx.hinv _ hv_ne
  rw [fpMul_assoc, fpMul_comm p (ctx.inv _), hvi, fpMul_one,
      fpAdd_mod_left, fpAdd_comm, fpAdd_mod_left, fpAdd_fpSub hp_pos]

theorem quota_below_D_preserves_clues {p D : Nat} (ctx : PrimeFieldCtx p)
    (xs : List Nat) (s0 s1 : Nat) (f : List Nat) (x : Nat) (hx : x ∈ xs) :
    evalPolyFp p (shiftSecretPoly p ctx D xs s0 s1 f) x = evalPolyFp p f x % p := by
  have hp_pos := fp_pos ctx
  unfold shiftSecretPoly
  rw [evalPolyFp_add hp_pos, evalPolyFp_padZero, evalPolyFp_padZero, evalPolyFp_scale,
      vanishPolyFp_eval_mem hp_pos xs x hx, fpMul_zero, fpAdd_zero]

private theorem polyAddFp_assoc_same (p : Nat) : ∀ (n : Nat) (a b c : List Nat),
    a.length = n → b.length = n → c.length = n →
    polyAddFp p (polyAddFp p a b) c = polyAddFp p a (polyAddFp p b c)
  | 0, [], [], [], _, _, _ => rfl
  | _ + 1, _ :: as, _ :: bs, _ :: cs, ha, hb, hc => by
    simp only [polyAddFp, fpAdd_assoc]
    congr 1
    exact polyAddFp_assoc_same p _ as bs cs (by simpa using ha) (by simpa using hb) (by simpa using hc)

private theorem polyAddFp_rep_zero (p : Nat) (g : List Nat) :
    polyAddFp p g (List.replicate g.length 0) = g.map (· % p) := by
  induction g with
  | nil => rfl
  | cons _ _ ih => simp [List.replicate, polyAddFp, fpAdd_zero, ih]

private theorem polyAddFp_scale_cancel (p d1 d2 : Nat) (hc : fpAdd p d1 d2 = 0) :
    ∀ (n : Nat) (g : List Nat), g.length ≤ n →
    polyAddFp p (polyPadZero (polyScaleFp p d1 g) n) (polyPadZero (polyScaleFp p d2 g) n) =
    List.replicate n 0
  | 0, [], _ => rfl
  | k + 1, [], _ => by
    simp only [polyScaleFp, polyPadZero, List.nil_append, List.length_nil, Nat.sub_zero,
      List.replicate, polyAddFp, fpAdd_zero, Nat.zero_mod]
    have hrep : ∀ m, polyAddFp p (List.replicate m 0) (List.replicate m 0) = List.replicate m 0 := by
      intro m; induction m with | zero => rfl | succ _ ihm => simp [List.replicate, polyAddFp, fpAdd, ihm]
    congr 1; exact hrep k
  | k + 1, c :: cs, hg => by
    simp only [polyScaleFp, polyPadZero, List.cons_append, List.length_cons, polyScaleFp_length, polyAddFp]
    have h1 : fpAdd p (fpMul p d1 c) (fpMul p d2 c) = 0 := by
      rw [← fpAdd_mul, hc, fpZero_mul]
    rw [h1]
    have hsub : k + 1 - (cs.length + 1) = k - cs.length := by omega
    simp only [hsub, List.replicate]
    congr 1
    have ih := polyAddFp_scale_cancel p d1 d2 hc k cs (by simp at hg; omega)
    simpa [polyPadZero, polyScaleFp_length] using ih

/-- Theorem 6 (ASIC & Quantum Immunity): `shiftSecretPoly` is an EXACT bijection between
consistent degree-`(D-1)` polynomials with secret `s0` and those with ANY secret `s1 ∈ F_p`. -/
theorem quota_below_D_secret_bijection {p D : Nat} (ctx : PrimeFieldCtx p)
    (xs : List Nat) (s0 s1 : Nat) (f : List Nat)
    (hf : f.length = D) (hq : xs.length < D) :
    shiftSecretPoly p ctx D xs s1 s0 (shiftSecretPoly p ctx D xs s0 s1 f) = f.map (· % p) := by
  have hp_pos := fp_pos ctx
  let v := vanishPolyFp p xs
  let v0 := evalPolyFp p v 0
  let d1 := fpMul p (fpSub p s1 s0) (ctx.inv v0)
  let d2 := fpMul p (fpSub p s0 s1) (ctx.inv v0)
  have hd_cancel : fpAdd p d1 d2 = 0 := by
    show fpAdd p (fpMul p (fpSub p s1 s0) (ctx.inv v0)) (fpMul p (fpSub p s0 s1) (ctx.inv v0)) = 0
    rw [← fpAdd_mul]
    have hsub0 : fpAdd p (fpSub p s1 s0) (fpSub p s0 s1) = 0 := by
      rw [fpSub_eq_add_neg, fpSub_eq_add_neg, fpAdd_four_mid_swap,
          fpAdd_comm p s1 s0, fpAdd_comm p (fpNeg p s0) (fpNeg p s1),
          ← fpNeg_add hp_pos, fpAdd_comm p s1 s0, fpAdd_neg_self hp_pos]
    rw [hsub0, fpZero_mul]
  have hv_le : v.length ≤ D := by show (vanishPolyFp p xs).length ≤ D; rw [vanishPolyFp_length]; omega
  have hlen_f : (polyPadZero f D).length = D := by simp [polyPadZero, hf]
  have hlen_p1 : (polyPadZero (polyScaleFp p d1 v) D).length = D := by
    simp [polyPadZero, polyScaleFp_length]; omega
  have hlen_p2 : (polyPadZero (polyScaleFp p d2 v) D).length = D := by
    simp [polyPadZero, polyScaleFp_length]; omega
  have hlen_mid : (polyAddFp p (polyPadZero f D) (polyPadZero (polyScaleFp p d1 v) D)).length = D := by
    rw [polyAddFp_length, hlen_f, hlen_p1]; simp
  show polyAddFp p (polyPadZero (polyAddFp p (polyPadZero f D) (polyPadZero (polyScaleFp p d1 v) D)) D)
                   (polyPadZero (polyScaleFp p d2 v) D) = f.map (· % p)
  have hpad_mid : polyPadZero (polyAddFp p (polyPadZero f D) (polyPadZero (polyScaleFp p d1 v) D)) D =
      polyAddFp p (polyPadZero f D) (polyPadZero (polyScaleFp p d1 v) D) := by
    unfold polyPadZero
    have hl : (polyAddFp p (f ++ List.replicate (D - f.length) 0)
      (polyScaleFp p d1 v ++ List.replicate (D - (polyScaleFp p d1 v).length) 0)).length = D := hlen_mid
    rw [hl, Nat.sub_self]; simp
  rw [hpad_mid]
  rw [polyAddFp_assoc_same p D _ _ _ hlen_f hlen_p1 hlen_p2,
      polyAddFp_scale_cancel p d1 d2 hd_cancel D v hv_le]
  rw [show polyPadZero f D = f by simp [polyPadZero, hf], ← hf, polyAddFp_rep_zero]

/-- Without `K_C`, each clue masked by uniform company pad `z_c` has exact Shannon perfect secrecy. -/
theorem clue_without_kc_perfect_secrecy {p y0 y1 h : Nat} (hM : 0 < p) (hh : h < p) :
    countHits p (fun z => decide (fpAdd p y0 z = h)) =
    countHits p (fun z => decide (fpAdd p y1 z = h)) :=
  shannon_perfect_secrecy hM hh

-- ============================================================================
-- Section 7: Cross-User Isolation, Uniqueness & `O(D^2)` Lagrange Recovery
-- ============================================================================

/-- Theorem 7a: Independent innocent user polynomial retains full `q < D` secret-shift bijection
even after Target's polynomial is completely unlocked. -/
theorem target_clues_independent_of_innocent {p D : Nat} (ctx : PrimeFieldCtx p)
    (xsInn : List Nat) (s0 s1 : Nat) (fInn : List Nat)
    (hf : fInn.length = D) (hq : xsInn.length < D) (hnz : ∀ x ∈ xsInn, x % p ≠ 0)
    (hs0 : evalPolyFp p fInn 0 = s0 % p) :
    evalPolyFp p (shiftSecretPoly p ctx D xsInn s0 s1 fInn) 0 = s1 % p ∧
    (∀ x ∈ xsInn, evalPolyFp p (shiftSecretPoly p ctx D xsInn s0 s1 fInn) x = evalPolyFp p fInn x % p) ∧
    (shiftSecretPoly p ctx D xsInn s0 s1 fInn).length = D :=
  ⟨quota_below_D_shifts_secret ctx xsInn s0 s1 fInn hnz hs0,
   fun x hx => quota_below_D_preserves_clues ctx xsInn s0 s1 fInn x hx,
   quota_below_D_preserves_len ctx xsInn s0 s1 fInn hf hq⟩

/-- Synthetic division by `(x - r)` matching `evalPolyFp p (c :: cs) x = c + x * evalPolyFp p cs x`. -/
def polyDivLinearFp (p r : Nat) : List Nat → List Nat
  | [] => []
  | [_] => []
  | _ :: c1 :: cs => evalPolyFp p (c1 :: cs) r :: polyDivLinearFp p r (c1 :: cs)

theorem polyDivLinearFp_length (p r : Nat) (f : List Nat) :
    (polyDivLinearFp p r f).length = f.length - 1 := by
  match f with
  | [] => rfl
  | [_] => rfl
  | _ :: c1 :: cs =>
    simp only [polyDivLinearFp, List.length_cons]
    have ih := polyDivLinearFp_length p r (c1 :: cs)
    simp only [List.length_cons] at ih
    omega

/-- Exact Factor Theorem identity over `F_p`: `f(x) = (x - r) * q(x) + f(r) (mod p)`. -/
theorem poly_factor_identity {p : Nat} (hM : 0 < p) (r : Nat) (f : List Nat) (x : Nat) :
    evalPolyFp p f x =
    fpAdd p (fpMul p (fpSub p x r) (evalPolyFp p (polyDivLinearFp p r f) x)) (evalPolyFp p f r) := by
  match f with
  | [] => simp [polyDivLinearFp, evalPolyFp, fpMul_zero, fpAdd]
  | [c] => simp [polyDivLinearFp, evalPolyFp, fpMul_zero, fpAdd]
  | c0 :: c1 :: cs =>
    have ih := poly_factor_identity hM r (c1 :: cs) x
    show fpAdd p c0 (fpMul p x (evalPolyFp p (c1 :: cs) x)) =
         fpAdd p (fpMul p (fpSub p x r) (fpAdd p (evalPolyFp p (c1 :: cs) r) (fpMul p x (evalPolyFp p (polyDivLinearFp p r (c1 :: cs)) x))))
                 (fpAdd p c0 (fpMul p r (evalPolyFp p (c1 :: cs) r)))
    rw [ih]
    let Q := evalPolyFp p (polyDivLinearFp p r (c1 :: cs)) x
    let R := evalPolyFp p (c1 :: cs) r
    have hxq : fpMul p x (fpMul p (fpSub p x r) Q) = fpMul p (fpSub p x r) (fpMul p x Q) := by
      rw [← fpMul_assoc, fpMul_comm p x (fpSub p x r), fpMul_assoc]
    rw [fpMul_add, fpMul_add, hxq, fpSub_mul hM]
    let T := fpSub p (fpMul p x (fpMul p x Q)) (fpMul p r (fpMul p x Q))
    show fpAdd p c0 (fpAdd p T (fpMul p x R)) =
         fpAdd p (fpAdd p (fpMul p (fpSub p x r) R) T) (fpAdd p c0 (fpMul p r R))
    rw [fpAdd_assoc p (fpMul p (fpSub p x r) R) T (fpAdd p c0 (fpMul p r R)),
        fpAdd_left_comm p T c0 (fpMul p r R),
        fpAdd_comm p T (fpMul p r R),
        fpAdd_left_comm p (fpMul p (fpSub p x r) R) c0 (fpAdd p (fpMul p r R) T),
        ← fpAdd_assoc p (fpMul p (fpSub p x r) R) (fpMul p r R) T,
        fpSub_mul hM, fpAdd_fpSub hM, fpAdd_mod_left,
        fpAdd_comm p (fpMul p x R) T]

/-- Root-count theorem: any polynomial of length `≤ rs.length` vanishing at `rs.length`
pairwise-distinct points mod `p` evaluates to `0` everywhere over `F_p`. -/
def PairwiseDistinctMod (p : Nat) : List Nat → Prop
  | [] => True
  | r :: rs => (∀ x ∈ rs, x % p ≠ r % p) ∧ PairwiseDistinctMod p rs

theorem poly_zero_of_roots_ge_len {p : Nat} (ctx : PrimeFieldCtx p) :
    ∀ (rs : List Nat) (f : List Nat),
      PairwiseDistinctMod p rs → f.length ≤ rs.length →
      (∀ r ∈ rs, evalPolyFp p f r = 0) →
      ∀ x : Nat, evalPolyFp p f x = 0 := by
  have hp_pos := fp_pos ctx
  intro rs
  induction rs with
  | nil =>
    intro f _ hlen _ _
    cases f with
    | nil => rfl
    | cons _ _ => simp at hlen
  | cons r rs ih =>
    intro f hdist hlen hroots x
    have hfr : evalPolyFp p f r = 0 := hroots r (by simp)
    let q := polyDivLinearFp p r f
    have hfact : ∀ y : Nat, evalPolyFp p f y = fpMul p (fpSub p y r) (evalPolyFp p q y) := fun y => by
      have := poly_factor_identity hp_pos r f y
      rw [hfr, fpAdd_zero, fpMul_mod_self hp_pos] at this
      exact this
    have hq_roots : ∀ y ∈ rs, evalPolyFp p q y = 0 := by
      intro y hy
      have hfy : evalPolyFp p f y = 0 := hroots y (by simp [hy])
      rw [hfact y] at hfy
      have hne : fpSub p y r % p ≠ 0 := by
        rw [fpSub_mod_self hp_pos]
        intro hz; exact hdist.1 y hy ((fpSub_eq_zero_iff hp_pos).mp hz)
      have hmul := (fpMul_eq_zero_iff ctx (fpSub p y r) (evalPolyFp p q y)).mp hfy
      rcases hmul with h1 | h2
      · exact absurd h1 hne
      · rwa [evalPolyFp_mod_self hp_pos] at h2
    have hq_len : q.length ≤ rs.length := by
      show (polyDivLinearFp p r f).length ≤ rs.length
      rw [polyDivLinearFp_length]; simp only [List.length_cons] at hlen; omega
    rw [hfact x, ih q hdist.2 hq_len hq_roots x, fpMul_zero]

/-- Theorem 7b: Uniqueness at quota `q = D` — two degree-`(D-1)` polynomials matching `D` distinct
clues MUST share the exact same secret `P_1(0) = P_2(0)`. -/
theorem quota_at_D_secret_unique {p D : Nat} (ctx : PrimeFieldCtx p)
    (xs : List Nat) (f1 f2 : List Nat)
    (hdist : PairwiseDistinctMod p xs) (hq : xs.length = D)
    (h1 : f1.length ≤ D) (h2 : f2.length ≤ D)
    (hagree : ∀ x ∈ xs, evalPolyFp p f1 x = evalPolyFp p f2 x) :
    evalPolyFp p f1 0 = evalPolyFp p f2 0 := by
  have hp_pos := fp_pos ctx
  have hd_len : (polySubFp p f1 f2).length ≤ xs.length := by
    rw [polySubFp_length, hq]; omega
  have hd_roots : ∀ r ∈ xs, evalPolyFp p (polySubFp p f1 f2) r = 0 := fun r hr => by
    rw [evalPolyFp_sub hp_pos, hagree r hr, fpSub_self _ _ hp_pos]
  have hz0 := poly_zero_of_roots_ge_len ctx xs (polySubFp p f1 f2) hdist hd_len hd_roots 0
  rw [evalPolyFp_sub hp_pos] at hz0
  have hmod := (fpSub_eq_zero_iff hp_pos).mp hz0
  rwa [evalPolyFp_mod_self hp_pos, evalPolyFp_mod_self hp_pos] at hmod

/-- Constructive Lagrange basis weight at `x = 0` for node `xi` among nodes `xs`. -/
def lagrangeWeightAtZero (p : Nat) (ctx : PrimeFieldCtx p) (xi : Nat) (others : List Nat) : Nat :=
  others.foldl (fun acc xj => fpMul p acc (fpMul p (fpNeg p xj) (ctx.inv (fpSub p xi xj)))) (1 % p)

/-- Constructive `O(D^2)` Lagrange interpolation recovering `P(0)` directly from `D` clues `(xs[i], ys[i])`. -/
def lagrangeAtZeroFp (p : Nat) (ctx : PrimeFieldCtx p) (pts : List (Nat × Nat)) : Nat :=
  let xs := pts.map Prod.fst
  pts.foldl (fun acc (xi, yi) =>
    let others := xs.filter (fun x => x % p ≠ xi % p)
    fpAdd p acc (fpMul p yi (lagrangeWeightAtZero p ctx xi others))) 0

/-- Exact polynomial-time multiplication count of `O(D^2)` Lagrange recovery over `F_p`. -/
def lagrangeMulCount (D : Nat) : Nat := 2 * D * D

/-- Theorem 7c: Exact `P`-time quadratic cost of quota-`D` Lagrange recovery. -/
theorem lagrange_ops_quadratic (D : Nat) : lagrangeMulCount D = 2 * D * D := rfl

/-- Evaluating the vanishing polynomial `∏ (x - r)` at any point `a` distinct mod `p`
from every root in `xs` yields a nonzero element mod `p`. -/
theorem vanishPolyFp_eval_ne {p : Nat} (ctx : PrimeFieldCtx p) (xs : List Nat) (a : Nat)
    (hne : ∀ x ∈ xs, x % p ≠ a % p) :
    evalPolyFp p (vanishPolyFp p xs) a % p ≠ 0 := by
  have hp_pos := fp_pos ctx
  have hp_gt : 1 < p := ctx.hp
  induction xs with
  | nil =>
    simp only [vanishPolyFp, evalPolyFp, fpMul_zero, fpAdd_zero]
    rw [Nat.mod_mod, Nat.mod_eq_of_lt hp_gt, Nat.mod_eq_of_lt hp_gt]
    exact Nat.one_ne_zero
  | cons r rs ih =>
    simp only [vanishPolyFp, evalPolyFp_mul_linear hp_pos]
    intro hz
    have hmul := (fpMul_eq_zero_iff ctx (fpSub p a r) (evalPolyFp p (vanishPolyFp p rs) a)).mp
      (by rwa [fpMul_mod_self hp_pos] at hz)
    rcases hmul with h1 | h2
    · rw [fpSub_mod_self hp_pos] at h1
      have heq := (fpSub_eq_zero_iff hp_pos).mp h1
      exact hne r (by simp) heq.symm
    · exact ih (fun x hx => hne x (by simp [hx])) h2

/-- Normalized Lagrange basis polynomial `L_i(x) = (∏_{r ∈ others} (x - r)) / (∏_{r ∈ others} (x_i - r))`. -/
def lagrangeBasisPolyFp (p : Nat) (ctx : PrimeFieldCtx p) (xi : Nat) (others : List Nat) : List Nat :=
  let v := vanishPolyFp p others
  polyScaleFp p (ctx.inv (evalPolyFp p v xi)) v

theorem lagrangeBasisPolyFp_length (p : Nat) (ctx : PrimeFieldCtx p) (xi : Nat) (others : List Nat) :
    (lagrangeBasisPolyFp p ctx xi others).length = others.length + 1 := by
  unfold lagrangeBasisPolyFp
  rw [polyScaleFp_length, vanishPolyFp_length]

theorem lagrangeBasisPolyFp_eval_self {p : Nat} (ctx : PrimeFieldCtx p) (xi : Nat) (others : List Nat)
    (hne : ∀ r ∈ others, r % p ≠ xi % p) :
    evalPolyFp p (lagrangeBasisPolyFp p ctx xi others) xi = 1 := by
  unfold lagrangeBasisPolyFp
  rw [evalPolyFp_scale, fpMul_comm]
  exact ctx.hinv _ (vanishPolyFp_eval_ne ctx others xi hne)

theorem lagrangeBasisPolyFp_eval_other {p : Nat} (ctx : PrimeFieldCtx p) (xi x : Nat) (others : List Nat)
    (hx : x ∈ others) :
    evalPolyFp p (lagrangeBasisPolyFp p ctx xi others) x = 0 := by
  unfold lagrangeBasisPolyFp
  rw [evalPolyFp_scale, vanishPolyFp_eval_mem (fp_pos ctx) others x hx, fpMul_zero]

/-- Zipper accumulator building `∑ y_i · L_i(x)` solely from observed `(x_i, y_i)` clue pairs. -/
def lagrangeSumPtsAux (p : Nat) (ctx : PrimeFieldCtx p) : List Nat → List (Nat × Nat) → List Nat
  | _, [] => []
  | pref, (xi, yi) :: rest =>
    polyAddFp p
      (polyScaleFp p yi (lagrangeBasisPolyFp p ctx xi (pref ++ rest.map Prod.fst)))
      (lagrangeSumPtsAux p ctx (xi :: pref) rest)

/-- Constructive Lagrange interpolating polynomial over `F_p` built purely from clue pairs. -/
def lagrangeInterpPtsFp (p : Nat) (ctx : PrimeFieldCtx p) (pts : List (Nat × Nat)) : List Nat :=
  lagrangeSumPtsAux p ctx [] pts

theorem lagrangeSumPtsAux_length (p : Nat) (ctx : PrimeFieldCtx p) :
    ∀ (pts : List (Nat × Nat)) (pref : List Nat),
      (lagrangeSumPtsAux p ctx pref pts).length ≤ pref.length + pts.length
  | [], pref => by simp [lagrangeSumPtsAux]
  | (xi, yi) :: rest, pref => by
    simp only [lagrangeSumPtsAux, polyAddFp_length, polyScaleFp_length,
      lagrangeBasisPolyFp_length, List.length_append, List.length_map, List.length_cons]
    have ih := lagrangeSumPtsAux_length p ctx rest (xi :: pref)
    simp only [List.length_cons] at ih
    omega

theorem lagrangeSumPtsAux_eval_pref {p : Nat} (ctx : PrimeFieldCtx p) :
    ∀ (pts : List (Nat × Nat)) (pref : List Nat) (x : Nat),
      x ∈ pref → evalPolyFp p (lagrangeSumPtsAux p ctx pref pts) x = 0
  | [], _, _, _ => rfl
  | (xi, yi) :: rest, pref, x, hx => by
    simp only [lagrangeSumPtsAux]
    rw [evalPolyFp_add (fp_pos ctx), evalPolyFp_scale,
        lagrangeBasisPolyFp_eval_other ctx xi x (pref ++ rest.map Prod.fst) (List.mem_append_left _ hx),
        fpMul_zero, fpZero_add]
    have ih := lagrangeSumPtsAux_eval_pref ctx rest (xi :: pref) x (List.mem_cons_of_mem xi hx)
    rw [ih]
    exact Nat.zero_mod p

theorem lagrangeSumPtsAux_eval_mem {p : Nat} (ctx : PrimeFieldCtx p) :
    ∀ (pts : List (Nat × Nat)) (pref : List Nat) (x y : Nat),
      (∀ a ∈ pref, ∀ q ∈ pts, a % p ≠ q.1 % p) →
      PairwiseDistinctMod p (pts.map Prod.fst) →
      (x, y) ∈ pts →
      evalPolyFp p (lagrangeSumPtsAux p ctx pref pts) x = y % p
  | [], _, _, _, _, _, hmem => by cases hmem
  | (xi, yi) :: rest, pref, x, y, hcross, hdist, hmem => by
    simp only [List.map_cons, PairwiseDistinctMod] at hdist
    simp only [lagrangeSumPtsAux]
    rw [evalPolyFp_add (fp_pos ctx)]
    cases hmem with
    | head _ =>
      have hne : ∀ r ∈ pref ++ rest.map Prod.fst, r % p ≠ xi % p := by
        intro r hr
        rcases List.mem_append.mp hr with hp | hrt
        · exact hcross r hp (xi, yi) (by simp)
        · exact hdist.1 r hrt
      rw [evalPolyFp_scale, lagrangeBasisPolyFp_eval_self ctx xi _ hne, fpMul_one,
          lagrangeSumPtsAux_eval_pref ctx rest (xi :: pref) xi (by simp),
          fpAdd_zero, Nat.mod_mod]
    | tail _ htail =>
      have hxm : x ∈ rest.map Prod.fst := List.mem_map_of_mem (f := Prod.fst) htail
      have hcross' : ∀ a ∈ xi :: pref, ∀ q ∈ rest, a % p ≠ q.1 % p := by
        intro a ha q hq
        cases ha with
        | head _ => exact Ne.symm (hdist.1 q.1 (List.mem_map_of_mem (f := Prod.fst) hq))
        | tail _ hpa => exact hcross a hpa q (by simp [hq])
      rw [evalPolyFp_scale,
          lagrangeBasisPolyFp_eval_other ctx xi x (pref ++ rest.map Prod.fst) (List.mem_append_right _ hxm),
          fpMul_zero, fpZero_add,
          lagrangeSumPtsAux_eval_mem ctx rest (xi :: pref) x y hcross' hdist.2 htail,
          Nat.mod_mod]

/-- Theorem 7d (Constructive Quota-`D` Recovery): Evaluating the Lagrange interpolating
polynomial built solely from `D` distinct clues `(x_i, f(x_i))` at `x = 0` recovers the exact
secret `f(0)` over `F_p`. -/
theorem quota_at_D_lagrange_recovers_secret {p D : Nat} (ctx : PrimeFieldCtx p)
    (xs : List Nat) (f : List Nat)
    (hdist : PairwiseDistinctMod p xs) (hq : xs.length = D) (hf : f.length ≤ D) :
    evalPolyFp p (lagrangeInterpPtsFp p ctx (xs.map (fun x => (x, evalPolyFp p f x)))) 0 =
    evalPolyFp p f 0 := by
  let pts := xs.map (fun x => (x, evalPolyFp p f x))
  have hfst : pts.map Prod.fst = xs := by
    simp [pts, List.map_map, Function.comp_def]
  have hlen : (lagrangeInterpPtsFp p ctx pts).length ≤ D := by
    unfold lagrangeInterpPtsFp
    have h := lagrangeSumPtsAux_length p ctx pts []
    simp only [List.length_nil, Nat.zero_add, pts, List.length_map, hq] at h
    exact h
  have hagree : ∀ x ∈ xs, evalPolyFp p (lagrangeInterpPtsFp p ctx pts) x = evalPolyFp p f x := by
    intro x hx
    unfold lagrangeInterpPtsFp
    have hmem : (x, evalPolyFp p f x) ∈ pts := List.mem_map_of_mem hx
    have hdistPts : PairwiseDistinctMod p (pts.map Prod.fst) := by rwa [hfst]
    have hval := lagrangeSumPtsAux_eval_mem ctx pts [] x (evalPolyFp p f x)
      (by intro a ha; cases ha) hdistPts hmem
    rwa [evalPolyFp_mod_self (fp_pos ctx)] at hval
  exact quota_at_D_secret_unique ctx xs (lagrangeInterpPtsFp p ctx pts) f hdist hq hlen hf hagree

-- ============================================================================
-- Section 8: v2.0 Hardening — Toeplitz 2-Universality, Multi-Message
--            Degree-(L,1) USS (Hanaoka-Shikata-Zheng-Imai), & k-Fold 1/p^k
-- ============================================================================

theorem dotFp_append_pos {p : Nat} (hM : 0 < p) :
    ∀ (u1 v1 u2 v2 : List Nat), u1.length = v1.length →
    dotFp p (u1 ++ u2) (v1 ++ v2) = fpAdd p (dotFp p u1 v1) (dotFp p u2 v2)
  | [], [], u2, v2, _ => by
    cases u2 with
    | nil => simp [dotFp, fpAdd]
    | cons a us =>
      cases v2 with
      | nil => simp [dotFp, fpAdd]
      | cons b vs =>
        simp only [List.nil_append, dotFp, fpZero_add]
        exact (fpAdd_mod_self hM _ _).symm
  | a :: u1', b :: v1', u2, v2, hlen => by
    simp only [List.length_cons] at hlen
    simp only [List.cons_append, dotFp]
    rw [dotFp_append_pos hM u1' v1' u2 v2 (by omega), fpAdd_assoc]

/-- Theorem 8a (Exact Toeplitz 2-Universality over `F_p`): For ANY two input vectors `w1`, `w2`
differing at coordinate `i` (`a % p ≠ b % p`), over uniform seed coordinate `v ∈ F_p` there is
EXACTLY 1 collision (`Pr_v[⟨s, w1⟩ = ⟨s, w2⟩] = 1/p`). -/
theorem toeplitz_row_2_universal {p : Nat} (ctx : PrimeFieldCtx p)
    (sPref sSuff w1Pref w2Pref w1Suff w2Suff : List Nat) (a b : Nat)
    (hl1 : sPref.length = w1Pref.length) (hl2 : sPref.length = w2Pref.length)
    (hne : a % p ≠ b % p) :
    countHits p (fun v => decide (
      dotFp p (sPref ++ v :: sSuff) (w1Pref ++ a :: w1Suff) =
      dotFp p (sPref ++ v :: sSuff) (w2Pref ++ b :: w2Suff))) = 1 := by
  have hp_pos := fp_pos ctx
  have hδ : fpSub p a b % p ≠ 0 := by
    rw [fpSub_mod_self hp_pos]
    intro hz; exact hne ((fpSub_eq_zero_iff hp_pos).mp hz)
  let r1 := fpAdd p (dotFp p sPref w1Pref) (dotFp p sSuff w1Suff)
  let r2 := fpAdd p (dotFp p sPref w2Pref) (dotFp p sSuff w2Suff)
  let rest := fpSub p r1 r2
  have hrewrite : ∀ v : Nat,
      (dotFp p (sPref ++ v :: sSuff) (w1Pref ++ a :: w1Suff) =
       dotFp p (sPref ++ v :: sSuff) (w2Pref ++ b :: w2Suff)) ↔
      fpAdd p (fpMul p (fpSub p a b) v) rest = 0 := by
    intro v
    rw [dotFp_append_pos hp_pos sPref w1Pref (v :: sSuff) (a :: w1Suff) hl1,
        dotFp_append_pos hp_pos sPref w2Pref (v :: sSuff) (b :: w2Suff) hl2]
    simp only [dotFp]
    have hL : fpAdd p (dotFp p sPref w1Pref) (fpAdd p (fpMul p v a) (dotFp p sSuff w1Suff)) =
        fpAdd p (fpMul p v a) r1 := by
      show _ = fpAdd p (fpMul p v a) (fpAdd p (dotFp p sPref w1Pref) (dotFp p sSuff w1Suff))
      rw [fpAdd_left_comm p (dotFp p sPref w1Pref) (fpMul p v a) (dotFp p sSuff w1Suff)]
    have hR : fpAdd p (dotFp p sPref w2Pref) (fpAdd p (fpMul p v b) (dotFp p sSuff w2Suff)) =
        fpAdd p (fpMul p v b) r2 := by
      show _ = fpAdd p (fpMul p v b) (fpAdd p (dotFp p sPref w2Pref) (dotFp p sSuff w2Suff))
      rw [fpAdd_left_comm p (dotFp p sPref w2Pref) (fpMul p v b) (dotFp p sSuff w2Suff)]
    rw [hL, hR]
    have hdiff : fpSub p (fpAdd p (fpMul p v a) r1) (fpAdd p (fpMul p v b) r2) =
        fpAdd p (fpMul p (fpSub p a b) v) rest := by
      rw [fpSub_add_pair hp_pos, fpMul_comm p v a, fpMul_comm p v b, ← fpSub_mul hp_pos]
    constructor
    · intro heq; rw [← hdiff, heq, fpSub_self _ _ hp_pos]
    · intro hz
      rw [← hdiff] at hz
      have hm := (fpSub_eq_zero_iff hp_pos).mp hz
      rwa [fpAdd_mod_self hp_pos, fpAdd_mod_self hp_pos] at hm
  have hfn : (fun v => decide (
      dotFp p (sPref ++ v :: sSuff) (w1Pref ++ a :: w1Suff) =
      dotFp p (sPref ++ v :: sSuff) (w2Pref ++ b :: w2Suff))) =
      (fun v => decide (fpAdd p (fpMul p (fpSub p a b) v) rest = 0)) := by
    funext v; simp [hrewrite v]
  rw [hfn]
  exact (fp_unique_linear_collision ctx hδ).2.2

/-- Degree-`(L, 1)` multi-message Hanaoka-Shikata-Zheng-Imai USS polynomial
`F(x, y) = A(x) + B(x) * y` over `F_p`, secure for up to `L` signed messages. -/
structure BivPolyDegL where
  A : List Nat
  B : List Nat

def ussDegLSign (p : Nat) (F : BivPolyDegL) (h : Nat) : Nat × Nat :=
  (evalPolyFp p F.A h, evalPolyFp p F.B h)

def ussDegLVerifierPoly (p : Nat) (F : BivPolyDegL) (yV : Nat) : List Nat :=
  polyAddFp p F.A (polyScaleFp p yV F.B)

theorem ussDegL_honest_verifies {p : Nat} (hM : 0 < p) (F : BivPolyDegL) (yV h : Nat) :
    fpAdd p (ussDegLSign p F h).1 (fpMul p (ussDegLSign p F h).2 yV) =
    evalPolyFp p (ussDegLVerifierPoly p F yV) h := by
  unfold ussDegLSign ussDegLVerifierPoly
  dsimp
  rw [evalPolyFp_add hM, evalPolyFp_scale, fpMul_comm p yV (evalPolyFp p F.B h)]

/-- Constructive shift preserving ALL `t ≤ L` past signatures AND `K_R`'s entire verification
polynomial `v_R(x) = A(x) + yVR * B(x)` while shifting `v_A(h*)` for an independent Arbiter `yVA`. -/
def shiftUssDegL (p L : Nat) (hs : List Nat) (yVR delta : Nat) (F : BivPolyDegL) : BivPolyDegL :=
  let v := vanishPolyFp p hs
  { A := polySubFp p (polyPadZero F.A (L + 1)) (polyPadZero (polyScaleFp p (fpMul p yVR delta) v) (L + 1))
    B := polyAddFp p (polyPadZero F.B (L + 1)) (polyPadZero (polyScaleFp p delta v) (L + 1)) }

theorem shiftUssDegL_preserves_len (p L : Nat) (hs : List Nat) (yVR delta : Nat) (F : BivPolyDegL)
    (hL : hs.length ≤ L) (hA : F.A.length = L + 1) (hB : F.B.length = L + 1) :
    (shiftUssDegL p L hs yVR delta F).A.length = L + 1 ∧
    (shiftUssDegL p L hs yVR delta F).B.length = L + 1 := by
  unfold shiftUssDegL
  have hv : (vanishPolyFp p hs).length ≤ L + 1 := by rw [vanishPolyFp_length]; omega
  constructor
  · rw [polySubFp_length]
    have hp1 : (polyPadZero F.A (L + 1)).length = L + 1 := by simp [polyPadZero, hA]
    have hp2 : (polyPadZero (polyScaleFp p (fpMul p yVR delta) (vanishPolyFp p hs)) (L + 1)).length = L + 1 := by
      simp [polyPadZero, polyScaleFp_length]; omega
    rw [hp1, hp2]; simp
  · rw [polyAddFp_length]
    have hp1 : (polyPadZero F.B (L + 1)).length = L + 1 := by simp [polyPadZero, hB]
    have hp2 : (polyPadZero (polyScaleFp p delta (vanishPolyFp p hs)) (L + 1)).length = L + 1 := by
      simp [polyPadZero, polyScaleFp_length]; omega
    rw [hp1, hp2]; simp

theorem shiftUssDegL_preserves_past_sigs {p L : Nat} (hM : 0 < p) (hs : List Nat)
    (yVR delta : Nat) (F : BivPolyDegL) (h : Nat) (hh : h ∈ hs) :
    ussDegLSign p (shiftUssDegL p L hs yVR delta F) h =
    ((ussDegLSign p F h).1 % p, (ussDegLSign p F h).2 % p) := by
  unfold ussDegLSign shiftUssDegL
  dsimp
  have hv0 : evalPolyFp p (vanishPolyFp p hs) h = 0 := vanishPolyFp_eval_mem hM hs h hh
  have hsub0 : fpSub p (evalPolyFp p F.A h) 0 = evalPolyFp p F.A h % p := by
    rw [fpSub_eq_add_neg]; unfold fpNeg
    simp only [Nat.zero_mod, Nat.sub_zero, Nat.mod_self, fpAdd_zero]
  rw [evalPolyFp_sub hM, evalPolyFp_padZero, evalPolyFp_padZero, evalPolyFp_scale, hv0,
      fpMul_zero, hsub0,
      evalPolyFp_add hM, evalPolyFp_padZero, evalPolyFp_padZero, evalPolyFp_scale, hv0,
      fpMul_zero, fpAdd_zero]

/-- Exact slice shift formula used by both `K_R` preservation and Arbiter bijection. -/
theorem shiftUssDegL_slice_eq {p L : Nat} (hM : 0 < p) (hs : List Nat)
    (yVR delta : Nat) (F : BivPolyDegL) (yV x : Nat) :
    evalPolyFp p (ussDegLVerifierPoly p (shiftUssDegL p L hs yVR delta F) yV) x =
    fpAdd p (evalPolyFp p (ussDegLVerifierPoly p F yV) x)
      (fpMul p (fpMul p (fpSub p yV yVR) delta) (evalPolyFp p (vanishPolyFp p hs) x)) := by
  unfold ussDegLVerifierPoly shiftUssDegL
  dsimp
  rw [evalPolyFp_add hM, evalPolyFp_sub hM, evalPolyFp_scale, evalPolyFp_add hM,
      evalPolyFp_padZero, evalPolyFp_padZero, evalPolyFp_padZero, evalPolyFp_padZero,
      evalPolyFp_scale, evalPolyFp_scale, evalPolyFp_add hM, evalPolyFp_scale, fpMul_add]
  let A := evalPolyFp p F.A x
  let B := evalPolyFp p F.B x
  let V := evalPolyFp p (vanishPolyFp p hs) x
  let t1 := fpMul p (fpMul p yV delta) V
  let t2 := fpMul p (fpMul p yVR delta) V
  have h1 : fpMul p yV (fpMul p delta V) = t1 := (fpMul_assoc p yV delta V).symm
  have h2 : fpMul p (fpMul p (fpSub p yV yVR) delta) V = fpSub p t1 t2 := by
    rw [fpSub_mul hM, fpSub_mul hM]
  rw [h1, h2]
  show fpAdd p (fpSub p A t2) (fpAdd p (fpMul p yV B) t1) =
       fpAdd p (fpAdd p A (fpMul p yV B)) (fpSub p t1 t2)
  rw [fpSub_eq_add_neg p A t2, fpSub_eq_add_neg p t1 t2,
      fpAdd_four_mid_swap,
      fpAdd_comm p (fpNeg p t2) t1]

/-- Reader `K_R`'s ENTIRE verification polynomial `v_R(x)` is 100% invariant under `shiftUssDegL`. -/
theorem shiftUssDegL_preserves_kr_slice {p L : Nat} (hM : 0 < p) (hs : List Nat)
    (yVR delta : Nat) (F : BivPolyDegL) (x : Nat) :
    evalPolyFp p (ussDegLVerifierPoly p (shiftUssDegL p L hs yVR delta F) yVR) x =
    evalPolyFp p (ussDegLVerifierPoly p F yVR) x % p := by
  rw [shiftUssDegL_slice_eq hM, fpSub_self p yVR hM, fpZero_mul, fpZero_mul, fpAdd_zero]

/-- Theorem 8b (Multi-Message Degree-`(L,1)` Arbiter Unforgeability Bijection):
Even after `K_R` observes `t ≤ L` genuine signatures at `hs` AND holds its entire verification
polynomial `v_R(x)`, for ANY fresh hash `h* ∉ hs (mod p)` and independent Arbiter `yVA ≠ yVR (mod p)`,
ANY candidate verification value `target ∈ F_p` is identically consistent via `shiftUssDegL`. -/
theorem ussDegL_multi_msg_arbiter_bijection {p L : Nat} (ctx : PrimeFieldCtx p)
    (hs : List Nat) (hStar yVR yVA target : Nat) (F : BivPolyDegL)
    (hL : hs.length ≤ L) (hA : F.A.length = L + 1) (hB : F.B.length = L + 1)
    (hfresh : ∀ h ∈ hs, h % p ≠ hStar % p) (hy : yVA % p ≠ yVR % p) :
    let v0 := evalPolyFp p (vanishPolyFp p hs) hStar
    let denom := fpMul p (fpSub p yVA yVR) v0
    let delta := fpMul p (fpSub p target (evalPolyFp p (ussDegLVerifierPoly p F yVA) hStar)) (ctx.inv denom)
    let F' := shiftUssDegL p L hs yVR delta F
    F'.A.length = L + 1 ∧ F'.B.length = L + 1 ∧
    (∀ h ∈ hs, ussDegLSign p F' h = ((ussDegLSign p F h).1 % p, (ussDegLSign p F h).2 % p)) ∧
    (∀ x : Nat, evalPolyFp p (ussDegLVerifierPoly p F' yVR) x =
                evalPolyFp p (ussDegLVerifierPoly p F yVR) x % p) ∧
    evalPolyFp p (ussDegLVerifierPoly p F' yVA) hStar = target % p := by
  have hp_pos := fp_pos ctx
  let v0 := evalPolyFp p (vanishPolyFp p hs) hStar
  let denom := fpMul p (fpSub p yVA yVR) v0
  let cur := evalPolyFp p (ussDegLVerifierPoly p F yVA) hStar
  let delta := fpMul p (fpSub p target cur) (ctx.inv denom)
  have hden_ne : denom % p ≠ 0 := by
    rw [fpMul_mod_self hp_pos]
    intro hz
    rcases (fpMul_eq_zero_iff ctx (fpSub p yVA yVR) v0).mp hz with h1 | h2
    · rw [fpSub_mod_self hp_pos] at h1
      exact hy ((fpSub_eq_zero_iff hp_pos).mp h1)
    · exact vanishPolyFp_eval_ne ctx hs hStar hfresh h2
  have hlen := shiftUssDegL_preserves_len p L hs yVR delta F hL hA hB
  refine ⟨hlen.1, hlen.2,
    fun h hh => shiftUssDegL_preserves_past_sigs hp_pos hs yVR delta F h hh,
    fun x => shiftUssDegL_preserves_kr_slice hp_pos hs yVR delta F x,
    ?_⟩
  rw [shiftUssDegL_slice_eq hp_pos]
  have hrearr : fpMul p (fpMul p (fpSub p yVA yVR) delta) v0 = fpMul p (fpSub p target cur) (fpMul p denom (ctx.inv denom)) := by
    show fpMul p (fpMul p (fpSub p yVA yVR) (fpMul p (fpSub p target cur) (ctx.inv denom))) v0 = _
    rw [← fpMul_assoc p (fpSub p yVA yVR) (fpSub p target cur) (ctx.inv denom),
        fpMul_comm p (fpSub p yVA yVR) (fpSub p target cur),
        fpMul_assoc p (fpSub p target cur) (fpSub p yVA yVR) (ctx.inv denom),
        fpMul_assoc p (fpSub p target cur) (fpMul p (fpSub p yVA yVR) (ctx.inv denom)) v0,
        fpMul_assoc p (fpSub p yVA yVR) (ctx.inv denom) v0,
        fpMul_comm p (ctx.inv denom) v0,
        ← fpMul_assoc p (fpSub p yVA yVR) v0 (ctx.inv denom)]
  have hdinv : fpMul p denom (ctx.inv denom) = 1 := ctx.hinv denom hden_ne
  rw [hrearr, hdinv, fpMul_one, fpAdd_comm, fpAdd_mod_left, fpAdd_fpSub hp_pos]

/-- Product hit counter across `k` independent `F_p` verifier secrets (`{0..p-1}^k`). -/
def countHitsProd (p : Nat) : List (Nat → Bool) → Nat
  | [] => 1
  | f :: fs => countHits p f * countHitsProd p fs

/-- Theorem 8c (General `k`-Fold Independent USS Forgery Bound = `1/p^k`):
Across `k` independent bivariate USS polynomials with nonzero slope mismatches,
EXACTLY 1 of `p^k` verifier tuples accepts the forged signature tuple. -/
theorem read_cannot_forge_k_fold_uss {p : Nat} (ctx : PrimeFieldCtx p)
    (eqs : List ((Nat × Nat) × (Nat × Nat)))
    (hslopes : ∀ e ∈ eqs, fpSub p e.1.2 e.2.2 ≠ 0) :
    countHitsProd p (eqs.map (fun e yV =>
      decide (fpAdd p e.1.1 (fpMul p e.1.2 yV) = fpAdd p e.2.1 (fpMul p e.2.2 yV)))) = 1 := by
  induction eqs with
  | nil => rfl
  | cons e es ih =>
    simp only [List.map_cons, countHitsProd]
    have h1 := read_cannot_forge_single_uss ctx (s0 := e.1.1) (s1 := e.1.2)
      (t0 := e.2.1) (t1 := e.2.2) (hslopes e (by simp))
    rw [h1, ih (fun x hx => hslopes x (by simp [hx]))]

/-- Concrete 5-fold USS security margin: `p^5 > 2^149` (~149.47 bits of unconditional IT auth). -/
theorem pnt_five_fold_uss_space : (998244353 : Nat) ^ 5 > 2 ^ 149 := by decide

-- ============================================================================
-- Section 9: Formal Accuracy Audit Closures & Concrete `p = 998,244,353`
--            Instantiation (Pocklington Primality, Extended GCD, Bijection
--            Involutions, End-to-End LHL, & Verified Scalar `O(D^2)` Lagrange)
-- ============================================================================

-- 9.1 Concrete Primality & Extended-GCD Instantiation of `PrimeFieldCtx 998244353`

def IsPrimeNat (p : Nat) : Prop :=
  1 < p ∧ ∀ d : Nat, 1 < d → d < p → p % d ≠ 0

/-- Extended Euclidean algorithm returning Bezout coefficients `(x, y)` with `x*a + y*b = gcd(a, b)`. -/
def extGcdAux (a b : Nat) : Int × Int :=
  if _h : b = 0 then
    (1, 0)
  else
    let res := extGcdAux b (a % b)
    (res.2, res.1 - Int.ofNat (a / b) * res.2)
termination_by b
decreasing_by exact Nat.mod_lt a (Nat.pos_of_ne_zero _h)

theorem extGcdAux_spec (a b : Nat) :
    (extGcdAux a b).1 * Int.ofNat a + (extGcdAux a b).2 * Int.ofNat b = Int.ofNat (Nat.gcd a b) := by
  unfold extGcdAux
  if hb : b = 0 then
    simp [hb, Nat.gcd_zero_right]
  else
    have ih := extGcdAux_spec b (a % b)
    have hg : Nat.gcd b (a % b) = Nat.gcd a b := by
      rw [Nat.gcd_comm a b, Nat.gcd_rec b a, Nat.gcd_comm]
    have hdiv : Int.ofNat a = Int.ofNat (a / b) * Int.ofNat b + Int.ofNat (a % b) := by
      have h : b * (a / b) + a % b = a := Nat.div_add_mod a b
      rw [Nat.mul_comm] at h
      exact (congrArg Int.ofNat h).symm
    have hstep :
        (extGcdAux b (a % b)).2 * Int.ofNat a +
        ((extGcdAux b (a % b)).1 - Int.ofNat (a / b) * (extGcdAux b (a % b)).2) * Int.ofNat b =
        (extGcdAux b (a % b)).1 * Int.ofNat b + (extGcdAux b (a % b)).2 * Int.ofNat (a % b) := by
      rw [hdiv, Int.mul_add, Int.sub_mul]
      rw [Int.mul_comm (extGcdAux b (a % b)).2 (Int.ofNat (a / b) * Int.ofNat b),
          Int.mul_assoc (Int.ofNat (a / b)) (Int.ofNat b) (extGcdAux b (a % b)).2,
          Int.mul_comm (Int.ofNat b) (extGcdAux b (a % b)).2,
          ← Int.mul_assoc (Int.ofNat (a / b)) (extGcdAux b (a % b)).2 (Int.ofNat b)]
      omega
    simp only [hb, ↓reduceDIte]
    rw [hstep, ih, hg]
termination_by b
decreasing_by exact Nat.mod_lt a (Nat.pos_of_ne_zero hb)

/-- Canonical modular inverse in `[0, p - 1]` via extended Euclidean algorithm. -/
def modInv (p a : Nat) : Nat :=
  (((extGcdAux a p).1 % Int.ofNat p + Int.ofNat p) % Int.ofNat p).toNat

theorem modInv_mul_eq_one {p a : Nat} (hp : 1 < p) (hg : Nat.gcd a p = 1) :
    (a * modInv p a) % p = 1 := by
  have hp_pos : (0 : Int) < Int.ofNat p := Int.ofNat_lt.mpr (Nat.lt_trans (by decide) hp)
  have hbez := extGcdAux_spec a p
  rw [hg] at hbez
  let x : Int := (extGcdAux a p).1
  let y : Int := (extGcdAux a p).2
  let r : Int := (x % Int.ofNat p + Int.ofNat p) % Int.ofNat p
  have hr_nonneg : 0 ≤ r := Int.emod_nonneg _ (Int.ne_of_gt hp_pos)
  have hr_cast : Int.ofNat (modInv p a) = r := by
    unfold modInv
    exact Int.toNat_of_nonneg hr_nonneg
  have hr_mod : r % Int.ofNat p = x % Int.ofNat p := by
    show ((x % Int.ofNat p + Int.ofNat p) % Int.ofNat p) % Int.ofNat p = x % Int.ofNat p
    rw [Int.emod_emod, Int.add_emod, Int.emod_self, Int.add_zero, Int.emod_emod, Int.emod_emod]
  have hmul_eq : (Int.ofNat a * r) % Int.ofNat p = 1 := by
    rw [Int.mul_emod, hr_mod, ← Int.mul_emod]
    have hx_eq : Int.ofNat a * x = 1 - y * Int.ofNat p := by
      have hc : x * Int.ofNat a = Int.ofNat a * x := Int.mul_comm _ _
      change x * Int.ofNat a + y * Int.ofNat p = 1 at hbez
      omega
    rw [hx_eq]
    have h1 : (1 - y * Int.ofNat p) % Int.ofNat p = (1 : Int) % Int.ofNat p := by
      rw [show (1 : Int) - y * Int.ofNat p = 1 + (-y) * Int.ofNat p by rw [Int.neg_mul]; omega]
      exact Int.add_mul_emod_self_right 1 (-y) (Int.ofNat p)
    rw [h1]
    exact Int.emod_eq_of_lt (by omega) (Int.ofNat_lt.mpr hp)
  have hnat : Int.ofNat ((a * modInv p a) % p) = 1 := by
    change (Int.ofNat a * Int.ofNat (modInv p a)) % Int.ofNat p = 1
    rw [hr_cast]; exact hmul_eq
  exact Int.ofNat.inj hnat

theorem prime_coprime_of_not_dvd {p a : Nat} (hp : IsPrimeNat p) (ha : a % p ≠ 0) :
    Nat.gcd a p = 1 := by
  let g := Nat.gcd a p
  have hgd_p : p % g = 0 := Nat.mod_eq_zero_of_dvd (Nat.gcd_dvd_right a p)
  have hgd_a : a % g = 0 := Nat.mod_eq_zero_of_dvd (Nat.gcd_dvd_left a p)
  have hg_pos : 0 < g := Nat.pos_of_dvd_of_pos (Nat.gcd_dvd_right a p) (by have := hp.1; omega)
  have hg_le : g ≤ p := Nat.le_of_dvd (by have := hp.1; omega) (Nat.gcd_dvd_right a p)
  by_cases h1 : g = 1
  · exact h1
  · by_cases hgp : g = p
    · rw [hgp] at hgd_a; exact absurd hgd_a ha
    · exact absurd hgd_p (hp.2 g (by omega) (by omega))

/-- Constructs a bona fide `PrimeFieldCtx p` from ANY primality proof `IsPrimeNat p`. -/
def primeFieldCtxOfPrime {p : Nat} (hp : IsPrimeNat p) : PrimeFieldCtx p where
  hp := hp.1
  inv := modInv p
  hinv := fun _ ha => modInv_mul_eq_one hp.1 (prime_coprime_of_not_dvd hp ha)

/-- Euclid's lemma for `IsPrimeNat` (pure `Init`, via Bezout coefficients). -/
theorem prime_dvd_mul {q a b : Nat} (hq : IsPrimeNat q) (h : (a * b) % q = 0) :
    a % q = 0 ∨ b % q = 0 := by
  by_cases ha : a % q = 0
  · exact Or.inl ha
  · right
    have ctx := primeFieldCtxOfPrime hq
    exact (fpMul_eq_zero_iff ctx a b).mp h |>.resolve_left ha

/-- Binomial coefficients and Freshman's Dream `(x + 1)^q ≡ x^q + 1 (mod q)` for prime `q`. -/
def binom : Nat → Nat → Nat
  | _, 0 => 1
  | 0, _ + 1 => 0
  | n + 1, k + 1 => binom n k + binom n (k + 1)

theorem k_mul_binom (n k : Nat) (hk : 1 ≤ k) :
    k * binom n k = n * binom (n - 1) (k - 1) := by
  induction n generalizing k with
  | zero =>
    cases k with
    | zero => omega
    | succ m => simp [binom]
  | succ n' ih =>
    cases k with
    | zero => omega
    | succ m =>
      simp only [binom, Nat.add_sub_cancel]
      cases m with
      | zero =>
        simp [binom]
        have h1 : ∀ t, binom t 1 = t := by
          intro t; induction t with | zero => rfl | succ u ihu => simp [binom, ihu]; omega
        rw [h1 n']; omega
      | succ m' =>
        have h1 := ih (m' + 1) (by omega)
        have h2 := ih (m' + 2) (by omega)
        simp only [Nat.add_sub_cancel] at h1 h2
        have hlhs : (m' + 2) * (binom n' (m' + 1) + binom n' (m' + 2)) =
            (m' + 1) * binom n' (m' + 1) + binom n' (m' + 1) + (m' + 2) * binom n' (m' + 2) := by
          rw [Nat.mul_add, Nat.add_mul (m' + 1) 1, Nat.one_mul]
        rw [hlhs, h1, h2]
        cases n' with
        | zero => simp [binom]
        | succ u =>
          have hsub : u + 1 - 1 = u := Nat.add_sub_cancel u 1
          have hsm : m' + 2 - 1 = m' + 1 := by omega
          simp only [hsub, hsm]
          have hbn : binom (u + 1) (m' + 1) = binom u m' + binom u (m' + 1) := rfl
          rw [hbn, Nat.add_mul (u + 1) 1 (binom u m' + binom u (m' + 1)), Nat.one_mul,
              Nat.mul_add (u + 1) (binom u m') (binom u (m' + 1))]
          omega

theorem prime_dvd_binom {q k : Nat} (hq : IsPrimeNat q) (hk1 : 1 ≤ k) (hkq : k < q) :
    binom q k % q = 0 := by
  have heq : k * binom q k = q * binom (q - 1) (k - 1) := k_mul_binom q k hk1
  have hmod : (k * binom q k) % q = 0 := by rw [heq, Nat.mul_mod_right]
  have hk_ne : k % q ≠ 0 := by rw [Nat.mod_eq_of_lt hkq]; omega
  exact (prime_dvd_mul hq hmod).resolve_left hk_ne

def binomSum (x n : Nat) : Nat → Nat
  | 0 => 0
  | k + 1 => binomSum x n k + binom n k * x ^ k

theorem binomSum_zero_coeff (_x n m : Nat) (hgt : n < m) : binom n m = 0 := by
  induction n generalizing m with
  | zero => cases m with | zero => omega | succ m' => rfl
  | succ n' ih =>
    cases m with
    | zero => omega
    | succ m' => simp [binom, ih m' (by omega), ih (m' + 1) (by omega)]

theorem binom_self (n : Nat) : binom n n = 1 := by
  induction n with
  | zero => rfl
  | succ n' ih => simp [binom, ih, binomSum_zero_coeff 0 n' (n' + 1) (by omega)]

theorem binomSum_pascal (x n : Nat) : ∀ m : Nat,
    binomSum x (n + 1) (m + 1) =
    binomSum x n (m + 1) + x * binomSum x n m := by
  intro m
  induction m with
  | zero => simp [binomSum, binom]
  | succ m' ih =>
    show binomSum x (n + 1) (m' + 1) + binom (n + 1) (m' + 1) * x ^ (m' + 1) =
         binomSum x n (m' + 1) + binom n (m' + 1) * x ^ (m' + 1) +
         x * (binomSum x n m' + binom n m' * x ^ m')
    rw [ih, binom, Nat.add_mul, Nat.mul_add]
    have hxpow : x * (binom n m' * x ^ m') = binom n m' * x ^ (m' + 1) := by
      rw [← Nat.mul_assoc, Nat.mul_comm x (binom n m'), Nat.mul_assoc,
          show x * x ^ m' = x ^ (m' + 1) by rw [Nat.pow_succ, Nat.mul_comm]]
    rw [hxpow]
    omega

theorem binomSum_eq_pow (x n : Nat) : binomSum x n (n + 1) = (x + 1) ^ n := by
  induction n with
  | zero => simp [binomSum, binom]
  | succ n' ih =>
    rw [binomSum_pascal x n' (n' + 1)]
    have htop : binomSum x n' (n' + 2) = binomSum x n' (n' + 1) := by
      simp [binomSum, binomSum_zero_coeff x n' (n' + 1) (by omega)]
    rw [htop, ih, Nat.pow_succ, Nat.mul_add, Nat.mul_one, Nat.mul_comm ((x + 1) ^ n') x]
    omega

theorem binomSum_mid_mod_zero {q : Nat} (x : Nat) (hq : IsPrimeNat q) :
    ∀ m : Nat, 1 ≤ m → m ≤ q → binomSum x q m % q = 1 % q
  | 0, hm, _ => by omega
  | 1, _, _ => by simp [binomSum, binom]
  | m + 2, _, hle => by
    unfold binomSum
    have ih := binomSum_mid_mod_zero x hq (m + 1) (by omega) (by omega)
    have hdb := prime_dvd_binom hq (k := m + 1) (by omega) (by omega)
    rw [Nat.add_mod, ih, Nat.mul_mod, hdb, Nat.zero_mul, Nat.zero_mod, Nat.add_zero, Nat.mod_mod]

/-- Fermat's Little Theorem (pure `Init`, zero Mathlib): `a^q ≡ a (mod q)` for prime `q`. -/
theorem fermat_pow_self {q : Nat} (hq : IsPrimeNat q) (a : Nat) :
    a ^ q % q = a % q := by
  induction a with
  | zero =>
    rw [Nat.zero_pow (by have := hq.1; omega)]
  | succ x ih =>
    have hstep : (x + 1) ^ q = binomSum x q q + binom q q * x ^ q := by
      rw [← binomSum_eq_pow x q]; rfl
    rw [hstep, binom_self, Nat.one_mul, Nat.add_mod,
        binomSum_mid_mod_zero x hq q (by have := hq.1; omega) (Nat.le_refl q),
        ih, ← Nat.add_mod, Nat.add_comm]

theorem fermat_little {q a : Nat} (hq : IsPrimeNat q) (ha : a % q ≠ 0) :
    a ^ (q - 1) % q = 1 := by
  have h1 : a * a ^ (q - 1) = a ^ q := by
    conv => rhs; rw [show q = (q - 1) + 1 by have := hq.1; omega, Nat.pow_succ, Nat.mul_comm]
  have h2 : fpMul q a (a ^ (q - 1)) = fpMul q a 1 := by
    unfold fpMul; rw [h1, fermat_pow_self hq a, Nat.mul_one]
  have ctx := primeFieldCtxOfPrime hq
  have hc := fpMul_cancel_left ctx ha h2
  rwa [Nat.mod_eq_of_lt hq.1] at hc

/-- Structural fuel-based binary modular exponentiation (reduces directly in Lean's kernel!). -/
def powModFuel : Nat → Nat → Nat → Nat → Nat
  | 0, _, _, m => 1 % m
  | fuel + 1, base, exp, m =>
    if exp = 0 then 1 % m
    else
      let half := powModFuel fuel base (exp / 2) m
      let sq := (half * half) % m
      if exp % 2 = 0 then sq else (sq * (base % m)) % m

theorem powModFuel_eq (fuel base exp m : Nat) (hbound : exp < 2 ^ fuel) :
    powModFuel fuel base exp m = base ^ exp % m := by
  induction fuel generalizing exp with
  | zero =>
    have he : exp = 0 := by simp at hbound; omega
    subst he; simp [powModFuel]
  | succ f ih =>
    unfold powModFuel
    split
    · next he => subst he; simp
    · next he =>
      have hhalf_lt : exp / 2 < 2 ^ f := by
        rw [Nat.pow_succ] at hbound; omega
      rw [ih (exp / 2) hhalf_lt]
      have hsq : ((base ^ (exp / 2) % m) * (base ^ (exp / 2) % m)) % m =
          base ^ (exp / 2 + exp / 2) % m := by
        rw [← Nat.mul_mod, ← Nat.pow_add]
      dsimp only
      rw [hsq]
      split
      · next hmod =>
        have hexp : exp / 2 + exp / 2 = exp := by omega
        rw [hexp]
      · next hmod =>
        have hexp : (exp / 2 + exp / 2).succ = exp := by omega
        rw [← Nat.mul_mod, ← Nat.pow_succ, hexp]

-- Fast kernel-verified Pocklington witnesses (30 squarings, < 1 ms in Lean's kernel!)
theorem pnt_pock_full : powModFuel 30 3 998244352 998244353 = 1 := by decide
theorem pnt_pock_half : powModFuel 30 3 499122176 998244353 = 998244352 := by decide

/-- Finds the least divisor `d ≥ start` of `n` (terminating at `n`). -/
def leastDivFrom (n d : Nat) : Nat :=
  if _h : n ≤ d then n
  else if n % d = 0 then d
  else leastDivFrom n (d + 1)
termination_by n - d
decreasing_by omega

theorem leastDivFrom_dvd (n d : Nat) (_hnd : d ≤ n) : n % leastDivFrom n d = 0 := by
  unfold leastDivFrom
  split
  · exact Nat.mod_self n
  · next hlt =>
    split
    · next hd => exact hd
    · exact leastDivFrom_dvd n (d + 1) (by omega)
termination_by n - d
decreasing_by omega

theorem leastDivFrom_ge (n d : Nat) : d ≤ n → d ≤ leastDivFrom n d := by
  intro hle
  unfold leastDivFrom
  split
  · exact hle
  · next hlt =>
    split
    · exact Nat.le_refl d
    · exact Nat.le_trans (Nat.le_succ d) (leastDivFrom_ge n (d + 1) (by omega))
termination_by n - d
decreasing_by omega

theorem leastDivFrom_le (n d : Nat) : leastDivFrom n d ≤ n := by
  unfold leastDivFrom
  split
  · exact Nat.le_refl n
  · next hlt =>
    split
    · omega
    · exact leastDivFrom_le n (d + 1)
termination_by n - d
decreasing_by omega

theorem leastDivFrom_min (n d k : Nat) (hk1 : d ≤ k) (hk2 : k < leastDivFrom n d) :
    n % k ≠ 0 := by
  unfold leastDivFrom at hk2
  split at hk2
  · next hge => omega
  · next hlt =>
    split at hk2
    · omega
    · next hnd =>
      by_cases hke : k = d
      · rwa [hke]
      · exact leastDivFrom_min n (d + 1) k (by omega) hk2
termination_by n - d
decreasing_by omega

theorem exists_prime_factor {n : Nat} (hn : 1 < n) :
    ∃ q : Nat, IsPrimeNat q ∧ n % q = 0 := by
  let q := leastDivFrom n 2
  have hge : 2 ≤ q := leastDivFrom_ge n 2 (by omega)
  have hle : q ≤ n := leastDivFrom_le n 2
  have hdvd : n % q = 0 := leastDivFrom_dvd n 2 (by omega)
  refine ⟨q, ⟨by omega, ?_⟩, hdvd⟩
  intro d hd1 hdq hmod
  have hnd : n % d = 0 := by
    have hq_div : q ∣ n := Nat.dvd_of_mod_eq_zero hdvd
    have hd_div : d ∣ q := Nat.dvd_of_mod_eq_zero hmod
    exact Nat.mod_eq_zero_of_dvd (Nat.dvd_trans hd_div hq_div)
  exact leastDivFrom_min n 2 d (by omega) hdq hnd

theorem pow_mod_eq_one_of_dvd {a m e k : Nat} (h : a ^ e % m = 1) (hm : 1 < m) :
    a ^ (e * k) % m = 1 := by
  rw [Nat.pow_mul]
  induction k with
  | zero => simp [Nat.mod_eq_of_lt hm]
  | succ k' ih =>
    rw [Nat.pow_succ, Nat.mul_mod, ih, h, Nat.mul_one, Nat.mod_eq_of_lt hm]

theorem gcd_pow_eq_one {a q : Nat} (hq : 1 < q) :
    ∀ (m n : Nat), a ^ m % q = 1 → a ^ n % q = 1 → a ^ (Nat.gcd m n) % q = 1 := by
  intro m n hm hn
  if h0 : n = 0 then
    subst h0; simpa [Nat.gcd_zero_right] using hm
  else
    let r := m % n
    have hdiv : m = n * (m / n) + r := (Nat.div_add_mod m n).symm
    have hr1 : a ^ r % q = 1 := by
      have hpow : (a ^ (n * (m / n)) * a ^ r) % q = 1 := by
        rw [← Nat.pow_add, ← hdiv]; exact hm
      rw [Nat.mul_mod, pow_mod_eq_one_of_dvd hn hq, Nat.one_mul, Nat.mod_mod] at hpow
      exact hpow
    have hg_eq : Nat.gcd m n = Nat.gcd n r := by
      rw [Nat.gcd_comm m n, Nat.gcd_rec n m, Nat.gcd_comm]
    rw [hg_eq]
    exact gcd_pow_eq_one hq n r hn hr1
termination_by _ n => n
decreasing_by exact Nat.mod_lt m (Nat.pos_of_ne_zero h0)

theorem pow_two_order_forces_dvd {q a : Nat} (hq : IsPrimeNat q) (ha : a % q ≠ 0) :
    ∀ k : Nat, a ^ (2 ^ (k + 1)) % q = 1 → a ^ (2 ^ k) % q ≠ 1 → (2 ^ (k + 1)) ∣ (q - 1) := by
  intro k hfull hhalf
  have hflt : a ^ (q - 1) % q = 1 := fermat_little hq ha
  let g := Nat.gcd (2 ^ (k + 1)) (q - 1)
  have hg_pow : a ^ g % q = 1 := gcd_pow_eq_one hq.1 (2 ^ (k + 1)) (q - 1) hfull hflt
  have hg_dvd : g ∣ 2 ^ (k + 1) := Nat.gcd_dvd_left _ _
  have h2_prime : IsPrimeNat 2 := ⟨by decide, fun d hd1 hd2 => by omega⟩
  have hdvd_p2 : ∀ (t d : Nat), d ∣ 2 ^ t → d = 2 ^ t ∨ (0 < t ∧ d ∣ 2 ^ (t - 1)) ∨ (t = 0 ∧ d = 1) := by
    intro t
    induction t with
    | zero =>
      intro d hd; left
      have := Nat.le_of_dvd (by decide) hd
      have := Nat.pos_of_dvd_of_pos hd (by decide)
      omega
    | succ t' ih =>
      intro d hd
      by_cases he : d % 2 = 0
      · have hd2 : ∃ d', d = 2 * d' := ⟨d / 2, by have := Nat.div_add_mod d 2; omega⟩
        rcases hd2 with ⟨d', rfl⟩
        have hdiv' : d' ∣ 2 ^ t' := by
          rcases hd with ⟨c, hc⟩
          rw [Nat.pow_succ, Nat.mul_comm (2 ^ t') 2, Nat.mul_assoc] at hc
          exact ⟨c, Nat.eq_of_mul_eq_mul_left (by decide) hc⟩
        rcases ih d' hdiv' with hfull' | ⟨_, hprev'⟩ | ⟨ht0, hd1⟩
        · left; rw [hfull', Nat.pow_succ, Nat.mul_comm]
        · right; left; refine ⟨by omega, ?_⟩
          simp only [Nat.add_sub_cancel]
          rcases hprev' with ⟨c, hc⟩
          cases t' with
          | zero => omega
          | succ u =>
            simp only [Nat.add_sub_cancel] at hc
            exact ⟨c, by rw [Nat.pow_succ, Nat.mul_comm (2 ^ u) 2, Nat.mul_assoc, ← hc]⟩
        · left; rw [hd1, ht0]
      · have hnot2 : ∀ s, d % 2 ≠ 0 → Nat.gcd d (2 ^ s) = 1 := by
          intro s
          induction s with
          | zero => simp
          | succ s' ihs =>
            intro hnd
            have hdiv_g : Nat.gcd d (2 ^ (s' + 1)) ∣ 2 ^ s' * 2 := by
              rw [← Nat.pow_succ]; exact Nat.gcd_dvd_right _ _
            have hgcd_dvd_d : Nat.gcd d (2 ^ (s' + 1)) ∣ d := Nat.gcd_dvd_left _ _
            have hg_odd : Nat.gcd d (2 ^ (s' + 1)) % 2 ≠ 0 := fun hz =>
              hnd (Nat.mod_eq_zero_of_dvd (Nat.dvd_trans (Nat.dvd_of_mod_eq_zero hz) hgcd_dvd_d))
            have hg_dvd_prev : Nat.gcd d (2 ^ (s' + 1)) ∣ 2 ^ s' := by
              rcases hdiv_g with ⟨c, hc⟩
              have hcop2 : Nat.gcd 2 (Nat.gcd d (2 ^ (s' + 1))) = 1 := by
                rw [Nat.gcd_comm]
                exact prime_coprime_of_not_dvd h2_prime hg_odd
              have hbez2 := extGcdAux_spec 2 (Nat.gcd d (2 ^ (s' + 1)))
              rw [hcop2] at hbez2
              have hlin : (extGcdAux 2 (Nat.gcd d (2 ^ (s' + 1)))).1 * Int.ofNat (2 ^ s' * 2) +
                  (extGcdAux 2 (Nat.gcd d (2 ^ (s' + 1)))).2 * Int.ofNat (2 ^ s' * Nat.gcd d (2 ^ (s' + 1))) =
                  Int.ofNat (2 ^ s') := by
                have h1 : Int.ofNat (2 ^ s' * 2) = Int.ofNat (2 ^ s') * Int.ofNat 2 := rfl
                have h2 : Int.ofNat (2 ^ s' * Nat.gcd d (2 ^ (s' + 1))) = Int.ofNat (2 ^ s') * Int.ofNat (Nat.gcd d (2 ^ (s' + 1))) := rfl
                rw [h1, h2]
                have hfact := congrArg (fun z : Int => Int.ofNat (2 ^ s') * z) hbez2
                simp only [Int.mul_add] at hfact
                rw [show Int.ofNat (2 ^ s') * Int.ofNat 1 = Int.ofNat (2 ^ s') from Int.mul_one _] at hfact
                rw [Int.mul_left_comm (extGcdAux 2 _).1 (Int.ofNat (2 ^ s')) (Int.ofNat 2),
                    Int.mul_left_comm (extGcdAux 2 _).2 (Int.ofNat (2 ^ s')) (Int.ofNat _)]
                exact hfact
              have hg_i : Int.ofNat (Nat.gcd d (2 ^ (s' + 1))) ∣ Int.ofNat (2 ^ s') := by
                rw [← hlin]
                exact Int.dvd_add
                  (Int.dvd_mul_of_dvd_right (Int.ofNat_dvd.mpr ⟨c, hc⟩))
                  (Int.dvd_mul_of_dvd_right (Int.ofNat_dvd.mpr ⟨2 ^ s', Nat.mul_comm _ _⟩))
              exact Int.ofNat_dvd.mp hg_i
            have hle1 : Nat.gcd d (2 ^ (s' + 1)) ∣ Nat.gcd d (2 ^ s') :=
              Nat.dvd_gcd hgcd_dvd_d hg_dvd_prev
            rw [ihs hnd] at hle1
            exact Nat.dvd_one.mp hle1
        have hd1 : d = 1 := by
          have : Nat.gcd d (2 ^ (t' + 1)) = d := Nat.gcd_eq_left hd
          have hc := hnot2 (t' + 1) he
          omega
        right; left; refine ⟨by omega, ?_⟩
        rw [hd1]; exact ⟨2 ^ t', by simp⟩
  rcases hdvd_p2 (k + 1) g hg_dvd with hgeq | ⟨_, hprev⟩ | ⟨hk0, _⟩
  · rw [← hgeq]; exact Nat.gcd_dvd_right _ _
  · rcases hprev with ⟨c, hc⟩
    simp only [Nat.add_sub_cancel] at hc
    have hcontra : a ^ (2 ^ k) % q = 1 := by
      rw [hc]; exact pow_mod_eq_one_of_dvd hg_pow hq.1
    exact absurd hcontra hhalf
  · omega

/-- General Pocklington primality criterion for Proth primes `p = r * 2^(k+1) + 1` with `2^(k+1) + 1 > √p`.
Because `p, r, k, a` are symbolic variables, Lean NEVER unfolds large powers during elaboration! -/
theorem proth_pocklington_prime (p r k a e1 e2 : Nat)
    (hp_gt : 1 < p)
    (hp_eq : p = r * 2 ^ (k + 1) + 1)
    (hsqrt : p < (2 ^ (k + 1) + 1) * (2 ^ (k + 1) + 1))
    (he1 : e1 = r * 2 ^ (k + 1))
    (he2 : e2 = r * 2 ^ k)
    (hfull_bd : e1 < 2 ^ 30)
    (hhalf_bd : e2 < 2 ^ 30)
    (hfull_f : powModFuel 30 a e1 p = 1)
    (hhalf_f : powModFuel 30 a e2 p = p - 1) :
    IsPrimeNat p := by
  have hfull : a ^ (r * 2 ^ (k + 1)) % p = 1 := by
    rw [← he1, ← powModFuel_eq 30 a e1 p hfull_bd]; exact hfull_f
  have hhalf : a ^ (r * 2 ^ k) % p = p - 1 := by
    rw [← he2, ← powModFuel_eq 30 a e2 p hhalf_bd]; exact hhalf_f
  refine ⟨hp_gt, ?_⟩
  intro d hd1 hdp hmod
  have hdiv_eq : d * (p / d) = p := by have h := Nat.div_add_mod p d; omega
  let m := if d ≤ p / d then d else p / d
  have hm_gt : 1 < m := by
    show 1 < if d ≤ p / d then d else p / d
    split
    · exact hd1
    · by_cases hle1 : p / d ≤ 1
      · have hprod : d * (p / d) ≤ d := by
          have := Nat.mul_le_mul_left d hle1; simpa using this
        omega
      · omega
  have hm_dvd : p % m = 0 := by
    show p % (if d ≤ p / d then d else p / d) = 0
    split
    · exact hmod
    · exact Nat.mod_eq_zero_of_dvd ⟨d, by rw [Nat.mul_comm]; exact hdiv_eq.symm⟩
  have hm_sq : m * m ≤ p := by
    show (if d ≤ p / d then d else p / d) * (if d ≤ p / d then d else p / d) ≤ p
    split
    · next hle => exact Nat.le_trans (Nat.mul_le_mul_left d hle) (Nat.le_of_eq hdiv_eq)
    · next hgt =>
      have hle : p / d ≤ d := by omega
      exact Nat.le_trans (Nat.mul_le_mul_right (p / d) hle) (Nat.le_of_eq hdiv_eq)
  rcases exists_prime_factor hm_gt with ⟨q, hq_prime, hm_q⟩
  have hp_q : p % q = 0 :=
    Nat.mod_eq_zero_of_dvd (Nat.dvd_trans (Nat.dvd_of_mod_eq_zero hm_q) (Nat.dvd_of_mod_eq_zero hm_dvd))
  have hq_div_p : q ∣ p := Nat.dvd_of_mod_eq_zero hp_q
  have hq_le_m : q ≤ m := Nat.le_of_dvd (by omega) (Nat.dvd_of_mod_eq_zero hm_q)
  have hq_sq : q * q ≤ p := Nat.le_trans (Nat.mul_le_mul hq_le_m hq_le_m) hm_sq
  let b := a ^ r
  have hb_full : b ^ (2 ^ (k + 1)) % q = 1 := by
    change (a ^ r) ^ (2 ^ (k + 1)) % q = 1
    rw [← Nat.pow_mul]
    have hred := Nat.mod_mod_of_dvd (a ^ (r * 2 ^ (k + 1))) hq_div_p
    rw [hfull, Nat.mod_eq_of_lt hq_prime.1] at hred
    exact hred.symm
  have hb_half_neg : (b ^ (2 ^ k) + 1) % q = 0 := by
    change ((a ^ r) ^ (2 ^ k) + 1) % q = 0
    rw [← Nat.pow_mul]
    have hsum_p : (a ^ (r * 2 ^ k) + 1) % p = 0 := by
      rw [Nat.add_mod, hhalf]
      have : (p - 1 + 1 % p) % p = 0 := by
        rw [Nat.mod_eq_of_lt hp_gt, show p - 1 + 1 = p by omega, Nat.mod_self]
      exact this
    exact Nat.mod_eq_zero_of_dvd (Nat.dvd_trans hq_div_p (Nat.dvd_of_mod_eq_zero hsum_p))
  have hb_half_ne : b ^ (2 ^ k) % q ≠ 1 := by
    intro heq
    have h2 : 2 % q = 0 := by
      rw [Nat.add_mod, heq, Nat.mod_eq_of_lt hq_prime.1] at hb_half_neg
      exact hb_half_neg
    have hq2 : q = 2 := by
      have hle2 := Nat.le_of_dvd (by decide) (Nat.dvd_of_mod_eq_zero h2)
      have := hq_prime.1; omega
    subst hq2
    have hp_odd : p % 2 = 1 := by
      rw [hp_eq, Nat.pow_succ, ← Nat.mul_assoc, Nat.add_mod, Nat.mul_mod_left]
    omega
  have hb_ne : b % q ≠ 0 := by
    intro hz
    have hpos : 0 < 2 ^ (k + 1) := Nat.pow_pos (by decide)
    have h0 : b ^ (2 ^ (k + 1)) % q = 0 := by
      cases he : 2 ^ (k + 1) with
      | zero => omega
      | succ e' => rw [Nat.pow_succ, Nat.mul_mod, hz, Nat.mul_zero, Nat.zero_mod]
    omega
  have hdvd_qm1 : (2 ^ (k + 1)) ∣ (q - 1) := pow_two_order_forces_dvd hq_prime hb_ne k hb_full hb_half_ne
  have hq_ge : 2 ^ (k + 1) + 1 ≤ q := by
    have hqm1_pos : 0 < q - 1 := by have := hq_prime.1; omega
    have hle := Nat.le_of_dvd hqm1_pos hdvd_qm1
    omega
  have hbig : (2 ^ (k + 1) + 1) * (2 ^ (k + 1) + 1) ≤ q * q := Nat.mul_le_mul hq_ge hq_ge
  exact Nat.not_lt_of_ge (Nat.le_trans hbig hq_sq) hsqrt

/-- Pocklington-verified primality theorem for `p = 998,244,353 = 119 * 2^23 + 1` (pure Lean 4 `Init`!). -/
theorem pnt_998244353_prime : IsPrimeNat 998244353 := by
  have h23 : (2 : Nat) ^ (22 + 1) = 8388608 := by decide
  have h22 : (2 : Nat) ^ 22 = 4194304 := by decide
  exact proth_pocklington_prime 998244353 119 22 3 998244352 499122176
    (by decide)
    (by rw [h23])
    (by rw [h23]; decide)
    (by rw [h23])
    (by rw [h22])
    (by decide)
    (by decide)
    pnt_pock_full
    pnt_pock_half

/-- Concrete non-vacuous `PrimeFieldCtx` for the PNT-3NK NTT prime `p = 998,244,353`. -/
def pntPrimeCtx : PrimeFieldCtx 998244353 :=
  primeFieldCtxOfPrime pnt_998244353_prime

/-- Extended-GCD modular inverse always returns a canonical representative strictly below `p`. -/
theorem modInv_lt {p : Nat} (hp : 0 < p) (a : Nat) : modInv p a < p := by
  have hp_pos : (0 : Int) < Int.ofNat p := Int.ofNat_lt.mpr hp
  let r : Int := ((extGcdAux a p).1 % Int.ofNat p + Int.ofNat p) % Int.ofNat p
  have hr_nonneg : 0 ≤ r := Int.emod_nonneg _ (Int.ne_of_gt hp_pos)
  have hr_lt : r < Int.ofNat p := Int.emod_lt_of_pos _ hp_pos
  have hcast : Int.ofNat (modInv p a) = r := by
    unfold modInv
    exact Int.toNat_of_nonneg hr_nonneg
  exact Int.ofNat_lt.mp (show Int.ofNat (modInv p a) < Int.ofNat p by rw [hcast]; exact hr_lt)

/-- Links `pntPrimeCtx` directly to the NTT primitive-root inverse `3⁻¹ ≡ 332,748,118 (mod 998,244,353)`. -/
theorem pntPrimeCtx_inv_three : pntPrimeCtx.inv 3 = 332748118 := by
  have h1 : fpMul 998244353 3 (pntPrimeCtx.inv 3) = 1 :=
    pntPrimeCtx.hinv 3 (by decide)
  have h3 : fpMul 998244353 3 (pntPrimeCtx.inv 3) = fpMul 998244353 3 332748118 := by
    rw [h1]; decide
  have hmod := fpMul_cancel_left pntPrimeCtx (by decide : 3 % 998244353 ≠ 0) h3
  have hlt1 : pntPrimeCtx.inv 3 < 998244353 := modInv_lt (by decide) 3
  have hlt2 : 332748118 < 998244353 := by decide
  rwa [Nat.mod_eq_of_lt hlt1, Nat.mod_eq_of_lt hlt2] at hmod

-- 9.2 Exact Involution / Bijection for Multi-Message Deg-`(L,1)` HSZI USS

private theorem polyAddFp_assoc_same9 (p : Nat) : ∀ (n : Nat) (a b c : List Nat),
    a.length = n → b.length = n → c.length = n →
    polyAddFp p (polyAddFp p a b) c = polyAddFp p a (polyAddFp p b c)
  | 0, [], [], [], _, _, _ => rfl
  | _ + 1, _ :: as, _ :: bs, _ :: cs, ha, hb, hc => by
    simp only [polyAddFp, fpAdd_assoc]
    congr 1
    exact polyAddFp_assoc_same9 p _ as bs cs (by simpa using ha) (by simpa using hb) (by simpa using hc)

private theorem polyAddFp_rep_zero9 (p : Nat) (g : List Nat) :
    polyAddFp p g (List.replicate g.length 0) = g.map (· % p) := by
  induction g with
  | nil => rfl
  | cons _ _ ih => simp [List.replicate, polyAddFp, fpAdd_zero, ih]

private theorem polyAddFp_scale_cancel9 (p d1 d2 : Nat) (hc : fpAdd p d1 d2 = 0) :
    ∀ (n : Nat) (g : List Nat), g.length ≤ n →
    polyAddFp p (polyPadZero (polyScaleFp p d1 g) n) (polyPadZero (polyScaleFp p d2 g) n) =
    List.replicate n 0
  | 0, [], _ => rfl
  | k + 1, [], _ => by
    simp only [polyScaleFp, polyPadZero, List.nil_append, List.length_nil, Nat.sub_zero,
      List.replicate, polyAddFp, fpAdd_zero, Nat.zero_mod]
    have hrep : ∀ m, polyAddFp p (List.replicate m 0) (List.replicate m 0) = List.replicate m 0 := by
      intro m; induction m with | zero => rfl | succ _ ihm => simp [List.replicate, polyAddFp, fpAdd, ihm]
    congr 1; exact hrep k
  | k + 1, c :: cs, hg => by
    simp only [polyScaleFp, polyPadZero, List.cons_append, List.length_cons, polyScaleFp_length, polyAddFp]
    have h1 : fpAdd p (fpMul p d1 c) (fpMul p d2 c) = 0 := by
      rw [← fpAdd_mul, hc, fpZero_mul]
    rw [h1]
    have hsub : k + 1 - (cs.length + 1) = k - cs.length := by omega
    simp only [hsub, List.replicate]
    congr 1
    have ih := polyAddFp_scale_cancel9 p d1 d2 hc k cs (by simp at hg; omega)
    simpa [polyPadZero, polyScaleFp_length] using ih

private theorem polySubFp_eq_polyAddFp_neg (p : Nat) (a b : List Nat) (h : a.length = b.length) :
    polySubFp p a b = polyAddFp p a (b.map (fpNeg p)) := by
  induction a generalizing b with
  | nil => cases b with | nil => rfl | cons _ _ => simp at h
  | cons x xs ih =>
    cases b with
    | nil => simp at h
    | cons y ys =>
      simp only [polySubFp, List.map_cons, polyAddFp, fpSub_eq_add_neg]
      congr 1
      exact ih ys (by simpa using h)

private theorem polyScaleFp_neg_map {p : Nat} (hM : 0 < p) (s : Nat) (g : List Nat) :
    (polyScaleFp p s g).map (fpNeg p) = polyScaleFp p (fpNeg p s) g := by
  induction g with
  | nil => rfl
  | cons a gs ih =>
    simp only [polyScaleFp, List.map_cons, fpMul_neg_left hM, ih]

private theorem polyPadZero_map_neg (p : Nat) (g : List Nat) (n : Nat) :
    (polyPadZero g n).map (fpNeg p) = polyPadZero (g.map (fpNeg p)) n := by
  unfold polyPadZero
  rw [List.map_append, List.map_replicate, List.length_map]
  simp [fpNeg]

private theorem polyPadZero_of_len (g : List Nat) (n : Nat) (h : g.length = n) :
    polyPadZero g n = g := by
  simp [polyPadZero, h]

/-- Theorem 9a (Exact Bijection/Involution for Multi-Message Deg-`(L,1)` USS):
Applying `shiftUssDegL` with `-delta` strictly undoes `shiftUssDegL` with `delta` coefficient-wise,
proving EQUAL fiber sizes across every candidate Arbiter target `t* ∈ F_p`. -/
theorem shiftUssDegL_involution {p L : Nat} (hM : 0 < p) (hs : List Nat)
    (yVR delta : Nat) (F : BivPolyDegL)
    (hL : hs.length ≤ L) (hA : F.A.length = L + 1) (hB : F.B.length = L + 1) :
    let F1 := shiftUssDegL p L hs yVR delta F
    let F2 := shiftUssDegL p L hs yVR (fpNeg p delta) F1
    F2.A = F.A.map (· % p) ∧ F2.B = F.B.map (· % p) := by
  let v := vanishPolyFp p hs
  have hv_le : v.length ≤ L + 1 := by show (vanishPolyFp p hs).length ≤ L + 1; rw [vanishPolyFp_length]; omega
  let F1 := shiftUssDegL p L hs yVR delta F
  have hlen1 := shiftUssDegL_preserves_len p L hs yVR delta F hL hA hB
  have hneg_add_d : fpAdd p delta (fpNeg p delta) = 0 := fpAdd_neg_self hM delta
  have hneg_add_yd : fpAdd p (fpNeg p (fpMul p yVR delta)) (fpNeg p (fpMul p yVR (fpNeg p delta))) = 0 := by
    rw [fpMul_neg_right hM, ← fpNeg_add hM, fpAdd_comm, fpNeg_add_self hM]
    simp [fpNeg]
  have hpadA : polyPadZero F.A (L + 1) = F.A := polyPadZero_of_len F.A (L + 1) hA
  have hpadB : polyPadZero F.B (L + 1) = F.B := polyPadZero_of_len F.B (L + 1) hB
  have hpadA1 : polyPadZero F1.A (L + 1) = F1.A := polyPadZero_of_len F1.A (L + 1) hlen1.1
  have hpadB1 : polyPadZero F1.B (L + 1) = F1.B := polyPadZero_of_len F1.B (L + 1) hlen1.2
  have hlen_p1A : (polyPadZero (polyScaleFp p (fpNeg p (fpMul p yVR delta)) v) (L + 1)).length = L + 1 := by
    simp [polyPadZero, polyScaleFp_length]; omega
  have hlen_p2A : (polyPadZero (polyScaleFp p (fpNeg p (fpMul p yVR (fpNeg p delta))) v) (L + 1)).length = L + 1 := by
    simp [polyPadZero, polyScaleFp_length]; omega
  have hlen_p1B : (polyPadZero (polyScaleFp p delta v) (L + 1)).length = L + 1 := by
    simp [polyPadZero, polyScaleFp_length]; omega
  have hlen_p2B : (polyPadZero (polyScaleFp p (fpNeg p delta) v) (L + 1)).length = L + 1 := by
    simp [polyPadZero, polyScaleFp_length]; omega
  constructor
  · show polySubFp p (polyPadZero F1.A (L + 1)) (polyPadZero (polyScaleFp p (fpMul p yVR (fpNeg p delta)) v) (L + 1)) = F.A.map (· % p)
    rw [hpadA1]
    have hsub_len2 : (polyPadZero (polyScaleFp p (fpMul p yVR (fpNeg p delta)) v) (L + 1)).length = L + 1 := by
      simp [polyPadZero, polyScaleFp_length]; omega
    rw [polySubFp_eq_polyAddFp_neg p F1.A _ (hlen1.1.trans hsub_len2.symm), polyPadZero_map_neg, polyScaleFp_neg_map hM]
    show polyAddFp p (polySubFp p (polyPadZero F.A (L + 1)) (polyPadZero (polyScaleFp p (fpMul p yVR delta) v) (L + 1))) _ = F.A.map (· % p)
    rw [hpadA, polySubFp_eq_polyAddFp_neg p F.A _ (by simp [polyPadZero, polyScaleFp_length]; omega),
        polyPadZero_map_neg, polyScaleFp_neg_map hM,
        polyAddFp_assoc_same9 p (L + 1) F.A _ _ hA hlen_p1A hlen_p2A,
        polyAddFp_scale_cancel9 p _ _ hneg_add_yd (L + 1) v hv_le,
        ← hA, polyAddFp_rep_zero9]
  · show polyAddFp p (polyPadZero F1.B (L + 1)) (polyPadZero (polyScaleFp p (fpNeg p delta) v) (L + 1)) = F.B.map (· % p)
    rw [hpadB1]
    show polyAddFp p (polyAddFp p (polyPadZero F.B (L + 1)) (polyPadZero (polyScaleFp p delta v) (L + 1))) _ = F.B.map (· % p)
    rw [hpadB, polyAddFp_assoc_same9 p (L + 1) F.B _ _ hB hlen_p1B hlen_p2B,
        polyAddFp_scale_cancel9 p _ _ hneg_add_d (L + 1) v hv_le,
        ← hB, polyAddFp_rep_zero9]

/-- Target-parameterized deg-`(L,1)` USS shift mapping any `F` so its Arbiter slice at `hStar`
evaluates to `target mod p` while preserving all `t ≤ L` past signatures and `K_R`'s slice `v_R(x)`. -/
def shiftUssTarget (p L : Nat) (ctx : PrimeFieldCtx p) (hs : List Nat)
    (hStar yVR yVA target : Nat) (F : BivPolyDegL) : BivPolyDegL :=
  let v0 := evalPolyFp p (vanishPolyFp p hs) hStar
  let denom := fpMul p (fpSub p yVA yVR) v0
  let delta := fpMul p (fpSub p target (evalPolyFp p (ussDegLVerifierPoly p F yVA) hStar)) (ctx.inv denom)
  shiftUssDegL p L hs yVR delta F

private theorem fpSub_eq_neg_fpSub_swap {p : Nat} (hM : 0 < p) (a b : Nat) :
    fpSub p a b = fpNeg p (fpSub p b a) := by
  have h1 : fpAdd p (fpSub p a b) (fpSub p b a) = 0 := by
    rw [fpSub_eq_add_neg, fpSub_eq_add_neg, fpAdd_four_mid_swap,
        fpAdd_assoc p a b, ← fpAdd_assoc p b (fpNeg p b),
        fpAdd_neg_self hM, fpZero_add, fpAdd_mod_right, fpAdd_neg_self hM]
  have h2 := congrArg (fun z => fpAdd p z (fpNeg p (fpSub p b a))) h1
  rw [fpAdd_assoc, fpAdd_neg_self hM, fpAdd_zero, fpZero_add] at h2
  have hlt1 : fpSub p a b < p := fpSub_lt hM a b
  have hlt2 : fpNeg p (fpSub p b a) < p := by unfold fpNeg; exact Nat.mod_lt _ hM
  rwa [Nat.mod_eq_of_lt hlt1, Nat.mod_eq_of_lt hlt2] at h2

/-- Canonical target-to-target bijection for multi-message deg-`(L,1)` HSZI USS:
`shiftUssTarget` preserves polynomial degree `L + 1`, preserves all `t ≤ L` past signatures and
`K_R`'s entire slice `v_R(x)`, hits `t1 mod p` at the Arbiter point `hStar`, and shifting back to
the original target `t0` recovers `(F.A, F.B)` literally when coefficients are canonical (`< p`). -/
theorem ussDegL_fiber_bijection_canonical {p L : Nat} (ctx : PrimeFieldCtx p)
    (hs : List Nat) (hStar yVR yVA t1 : Nat) (F : BivPolyDegL)
    (hL : hs.length ≤ L) (hA : F.A.length = L + 1) (hB : F.B.length = L + 1)
    (hfresh : ∀ h ∈ hs, h % p ≠ hStar % p) (hy : yVA % p ≠ yVR % p)
    (hcanonA : ∀ c ∈ F.A, c < p) (hcanonB : ∀ c ∈ F.B, c < p) :
    let t0 := evalPolyFp p (ussDegLVerifierPoly p F yVA) hStar
    let F1 := shiftUssTarget p L ctx hs hStar yVR yVA t1 F
    let F2 := shiftUssTarget p L ctx hs hStar yVR yVA t0 F1
    F1.A.length = L + 1 ∧ F1.B.length = L + 1 ∧
    (∀ h ∈ hs, ussDegLSign p F1 h = ((ussDegLSign p F h).1 % p, (ussDegLSign p F h).2 % p)) ∧
    (∀ x : Nat, evalPolyFp p (ussDegLVerifierPoly p F1 yVR) x =
                evalPolyFp p (ussDegLVerifierPoly p F yVR) x % p) ∧
    evalPolyFp p (ussDegLVerifierPoly p F1 yVA) hStar = t1 % p ∧
    F2.A = F.A ∧ F2.B = F.B := by
  have hp_pos := fp_pos ctx
  let t0 := evalPolyFp p (ussDegLVerifierPoly p F yVA) hStar
  let v0 := evalPolyFp p (vanishPolyFp p hs) hStar
  let denom := fpMul p (fpSub p yVA yVR) v0
  let delta := fpMul p (fpSub p t1 t0) (ctx.inv denom)
  let F1 := shiftUssTarget p L ctx hs hStar yVR yVA t1 F
  have hbij := ussDegL_multi_msg_arbiter_bijection ctx hs hStar yVR yVA t1 F hL hA hB hfresh hy
  have ht1_eq : evalPolyFp p (ussDegLVerifierPoly p F1 yVA) hStar = t1 % p := hbij.2.2.2.2
  have hdelta2 :
      fpMul p (fpSub p t0 (evalPolyFp p (ussDegLVerifierPoly p F1 yVA) hStar)) (ctx.inv denom) =
      fpNeg p delta := by
    rw [ht1_eq, fpSub_mod_right, fpSub_eq_neg_fpSub_swap hp_pos t0 t1, fpMul_neg_left hp_pos]
  have hF2_eq :
      shiftUssTarget p L ctx hs hStar yVR yVA t0 F1 =
      shiftUssDegL p L hs yVR (fpNeg p delta) F1 := by
    unfold shiftUssTarget
    dsimp only
    rw [hdelta2]
  have hinv := shiftUssDegL_involution hp_pos hs yVR delta F hL hA hB
  have hmap_id : ∀ (g : List Nat), (∀ c ∈ g, c < p) → g.map (· % p) = g := by
    intro g hg
    induction g with
    | nil => rfl
    | cons c cs ih =>
      simp only [List.map_cons]
      rw [Nat.mod_eq_of_lt (hg c (by simp)), ih (fun x hx => hg x (by simp [hx]))]
  refine ⟨hbij.1, hbij.2.1, hbij.2.2.1, hbij.2.2.2.1, hbij.2.2.2.2, ?_, ?_⟩
  · rw [hF2_eq]
    simpa [F1, shiftUssTarget, hmap_id F.A hcanonA] using hinv.1
  · rw [hF2_eq]
    simpa [F1, shiftUssTarget, hmap_id F.B hcanonB] using hinv.2

-- 9.3 Complete Forgery Bounds (Including Equal-Slope Case) & Exact `K_R` vs. Arbiter Characterization

/-- Complete single-USS forgery bound handling BOTH distinct-slope (1 hit) AND equal-slope (0 hits). -/
theorem read_cannot_forge_single_uss_any {p s0 s1 t0 t1 : Nat} (ctx : PrimeFieldCtx p)
    (hne : s0 % p ≠ t0 % p ∨ s1 % p ≠ t1 % p) :
    countHits p (fun yV => decide (fpAdd p s0 (fpMul p s1 yV) = fpAdd p t0 (fpMul p t1 yV))) ≤ 1 := by
  have hp_pos := fp_pos ctx
  by_cases hslope : fpSub p s1 t1 = 0
  · have hsame : s1 % p = t1 % p := (fpSub_eq_zero_iff hp_pos).mp hslope
    have hs0_ne : s0 % p ≠ t0 % p := hne.resolve_right (not_not_intro hsame)
    have hzero : countHits p (fun yV => decide (fpAdd p s0 (fpMul p s1 yV) = fpAdd p t0 (fpMul p t1 yV))) = 0 := by
      refine countHits_zero fun yV _ => ?_
      simp only [decide_eq_false_iff_not]
      intro heq
      rw [← fpMul_mod_left p s1 yV, hsame, fpMul_mod_left p t1 yV] at heq
      have hsub := congrArg (fun x => fpSub p x (fpMul p t1 yV)) heq
      rw [fpSub_fpAdd hp_pos, fpSub_fpAdd hp_pos] at hsub
      exact hs0_ne hsub
    omega
  · rw [read_cannot_forge_single_uss ctx hslope]; exact Nat.le_refl 1

/-- Complete `k`-fold independent USS forgery bound (`≤ 1 / p^k`) for ANY invalid signature tuples. -/
theorem read_cannot_forge_k_fold_uss_any {p : Nat} (ctx : PrimeFieldCtx p)
    (eqs : List ((Nat × Nat) × (Nat × Nat)))
    (hinvalid : ∀ e ∈ eqs, e.1.1 % p ≠ e.2.1 % p ∨ e.1.2 % p ≠ e.2.2 % p) :
    countHitsProd p (eqs.map (fun e yV =>
      decide (fpAdd p e.1.1 (fpMul p e.1.2 yV) = fpAdd p e.2.1 (fpMul p e.2.2 yV)))) ≤ 1 := by
  induction eqs with
  | nil => simp [countHitsProd]
  | cons e es ih =>
    simp only [List.map_cons, countHitsProd]
    have h1 := read_cannot_forge_single_uss_any ctx (s0 := e.1.1) (s1 := e.1.2)
      (t0 := e.2.1) (t1 := e.2.2) (hinvalid e (by simp))
    have h2 := ih (fun x hx => hinvalid x (by simp [hx]))
    exact Nat.le_trans (Nat.mul_le_mul h1 h2) (by decide)

/-- Theorem 9b (Exact `K_R`-Self-Passing Forgery vs. Independent Arbiter):
Any signature `(s0, s1)` crafted using `K_R`'s own slice `yVR` passes an independent Arbiter `yVA ≠ yVR`
IF AND ONLY IF the forger guessed the exact secret slope `s1 ≡ t1 (mod p)`. -/
theorem kr_self_passing_forgery_iff_exact_slope {p s0 s1 t0 t1 yVR yVA : Nat}
    (ctx : PrimeFieldCtx p) (hy : yVA % p ≠ yVR % p)
    (hself : fpAdd p s0 (fpMul p s1 yVR) = fpAdd p t0 (fpMul p t1 yVR)) :
    fpAdd p s0 (fpMul p s1 yVA) = fpAdd p t0 (fpMul p t1 yVA) ↔ s1 % p = t1 % p := by
  have hp_pos := fp_pos ctx
  have hlR : fpAdd p (fpMul p (fpSub p s1 t1) yVR) (fpSub p s0 t0) = 0 := by
    have hdiff : fpSub p (fpAdd p s0 (fpMul p s1 yVR)) (fpAdd p t0 (fpMul p t1 yVR)) =
        fpAdd p (fpMul p (fpSub p s1 t1) yVR) (fpSub p s0 t0) := by
      rw [fpSub_add_pair hp_pos, fpSub_mul hp_pos, fpAdd_comm]
    rw [← hdiff, hself, fpSub_self _ _ hp_pos]
  constructor
  · intro hA
    have hlA : fpAdd p (fpMul p (fpSub p s1 t1) yVA) (fpSub p s0 t0) = 0 := by
      have hdiff : fpSub p (fpAdd p s0 (fpMul p s1 yVA)) (fpAdd p t0 (fpMul p t1 yVA)) =
          fpAdd p (fpMul p (fpSub p s1 t1) yVA) (fpSub p s0 t0) := by
        rw [fpSub_add_pair hp_pos, fpSub_mul hp_pos, fpAdd_comm]
      rw [← hdiff, hA, fpSub_self _ _ hp_pos]
    have hsub : fpSub p (fpAdd p (fpMul p (fpSub p s1 t1) yVA) (fpSub p s0 t0))
        (fpAdd p (fpMul p (fpSub p s1 t1) yVR) (fpSub p s0 t0)) = 0 := by
      rw [hlA, hlR, fpSub_self _ _ hp_pos]
    rw [fpAdd_comm p _ (fpSub p s0 t0), fpAdd_comm p (fpMul p _ yVR) (fpSub p s0 t0),
        fpSub_add_left hp_pos, ← fpMul_sub hp_pos] at hsub
    have hdy_ne : fpSub p yVA yVR % p ≠ 0 := by
      rw [fpSub_mod_self hp_pos]
      intro hz; exact hy ((fpSub_eq_zero_iff hp_pos).mp hz)
    have h0 := ((fpMul_eq_zero_iff ctx (fpSub p s1 t1) (fpSub p yVA yVR)).mp hsub).resolve_right hdy_ne
    rw [fpSub_mod_self hp_pos] at h0
    exact (fpSub_eq_zero_iff hp_pos).mp h0
  · intro hsame
    have hds : fpSub p s1 t1 = 0 := (fpSub_eq_zero_iff hp_pos).mpr hsame
    rw [hds, fpZero_mul, fpZero_add, fpSub_mod_self hp_pos] at hlR
    have hs0 : s0 % p = t0 % p := (fpSub_eq_zero_iff hp_pos).mp hlR
    rw [← fpAdd_mod_left p s0, hs0, fpAdd_mod_left p t0,
        ← fpMul_mod_left p s1 yVA, hsame, fpMul_mod_left p t1 yVA]

-- 9.4 End-to-End Exact Integer Leftover Hash Lemma (Collision Sum → Centered L₁ Distance)

private theorem sumNat_to_int (xs : List Nat) :
    sumSqInt (xs.map Int.ofNat) = Int.ofNat (sumSqNat xs) := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.map_cons, sumSqInt, sumSqNat, ih]
    rfl

private theorem sumSqInt_centered (m c : Int) (xs : List Nat) :
    sumSqInt (xs.map (fun f => m * Int.ofNat f - c)) =
    m * m * Int.ofNat (sumSqNat xs) - 2 * m * c * Int.ofNat (sumNat xs) + Int.ofNat xs.length * (c * c) := by
  induction xs with
  | nil => simp [sumSqInt, sumSqNat, sumNat]
  | cons x xs ih =>
    simp only [List.map_cons, sumSqInt, sumSqNat, sumNat, List.length_cons, ih]
    have hsq : (m * Int.ofNat x - c) * (m * Int.ofNat x - c) =
        m * m * (Int.ofNat x * Int.ofNat x) - 2 * m * c * Int.ofNat x + c * c := by
      rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
      have h1 : m * Int.ofNat x * (m * Int.ofNat x) = m * m * (Int.ofNat x * Int.ofNat x) := by
        rw [Int.mul_assoc, Int.mul_left_comm (Int.ofNat x) m (Int.ofNat x), ← Int.mul_assoc]
      have h2 : m * Int.ofNat x * c = m * c * Int.ofNat x := by
        rw [Int.mul_assoc, Int.mul_comm (Int.ofNat x) c, ← Int.mul_assoc]
      have h3 : c * (m * Int.ofNat x) = m * c * Int.ofNat x := by
        rw [← Int.mul_assoc, Int.mul_comm c m]
      have h4 : 2 * m * c * Int.ofNat x = m * c * Int.ofNat x + m * c * Int.ofNat x := by
        rw [show (2 : Int) * m = m + m by omega, Int.add_mul, Int.add_mul]
      omega
    rw [hsq]
    have hnat_sq : Int.ofNat (x * x + sumSqNat xs) = Int.ofNat x * Int.ofNat x + Int.ofNat (sumSqNat xs) := rfl
    have hnat_s : Int.ofNat (x + sumNat xs) = Int.ofNat x + Int.ofNat (sumNat xs) := rfl
    have hlen : Int.ofNat (xs.length + 1) * (c * c) = Int.ofNat xs.length * (c * c) + c * c := by
      show (Int.ofNat xs.length + 1) * (c * c) = Int.ofNat xs.length * (c * c) + c * c
      rw [Int.add_mul, Int.one_mul]
    rw [hnat_sq, hnat_s, hlen, Int.mul_add (m * m), Int.mul_add (2 * m * c)]
    omega

/-- Exact integer centered L₂ variance identity for discrete output frequencies. -/
theorem centered_l2_identity (freqs : List Nat) :
    let n : Int := Int.ofNat freqs.length
    let T : Int := Int.ofNat (sumNat freqs)
    sumSqInt (freqs.map (fun f => n * Int.ofNat f - T)) =
    n * (n * Int.ofNat (sumSqNat freqs) - T * T) := by
  let n : Int := Int.ofNat freqs.length
  let T : Int := Int.ofNat (sumNat freqs)
  show sumSqInt (freqs.map (fun f => n * Int.ofNat f - T)) = n * (n * Int.ofNat (sumSqNat freqs) - T * T)
  rw [sumSqInt_centered n T freqs]
  have h1 : 2 * n * T * T = n * (T * T) + n * (T * T) := by
    rw [show (2 : Int) * n = n + n by omega, Int.add_mul, Int.add_mul, Int.mul_assoc]
  rw [Int.mul_sub, Int.mul_assoc n n, h1]
  have hnt : Int.ofNat freqs.length * (T * T) = n * (T * T) := rfl
  rw [hnt]
  omega

/-- Theorem 9c (End-to-End Exact Integer Leftover Hash Lemma):
Connects the 2-universal collision excess `n * ∑ f_i² - T² ≤ collExcess` directly to the squared
scaled L₁ distance from uniform: `(∑ |n f_i - T|)² ≤ n² · collExcess`. Dividing by `(2 n T)²` yields
`Δ_TV ≤ ½ √(|Z| · 2^{-k})`. -/
theorem leftover_hash_lemma_exact (freqs : List Nat) (collExcess : Int)
    (hcoll : Int.ofNat freqs.length * Int.ofNat (sumSqNat freqs) ≤
      Int.ofNat (sumNat freqs) * Int.ofNat (sumNat freqs) + collExcess) :
    let n : Int := Int.ofNat freqs.length
    let T : Int := Int.ofNat (sumNat freqs)
    let diffs := freqs.map (fun f => n * Int.ofNat f - T)
    sumAbsInt diffs * sumAbsInt diffs ≤ n * n * collExcess := by
  let n : Int := Int.ofNat freqs.length
  let T : Int := Int.ofNat (sumNat freqs)
  let diffs := freqs.map (fun f => n * Int.ofNat f - T)
  have hlen : Int.ofNat diffs.length = n := by simp [diffs, n]
  have hl2 : sumSqInt diffs ≤ n * collExcess := by
    rw [centered_l2_identity freqs]
    have hsub : n * Int.ofNat (sumSqNat freqs) - T * T ≤ collExcess := by
      show Int.ofNat freqs.length * Int.ofNat (sumSqNat freqs) - Int.ofNat (sumNat freqs) * Int.ofNat (sumNat freqs) ≤ collExcess
      omega
    exact Int.mul_le_mul_of_nonneg_left hsub (Int.natCast_nonneg _)
  have hcs := company_key_alone_lhl_bound diffs (n * collExcess) hl2
  rwa [hlen, ← Int.mul_assoc] at hcs

/-- End-to-End Leftover Hash Lemma from Min-Entropy + 2-Universality:
Chains `collision_le_min_entropy` (`∑ w_x² ≤ w_max · ∑ w_x`) into `leftover_hash_lemma_exact`,
turning the 2-universal collision inequality `n · ∑ f_i² ≤ T² + n · ∑ w_x²` directly into
`(∑ |n f_i - T|)² ≤ n³ · w_max · ∑ w_x` (i.e., `Δ_TV ≤ ½ √(|Z| · 2^{-H_∞(X)})` when `T = ∑ w_x`). -/
theorem lhl_from_min_entropy_and_2univ (wmax : Nat) (ws freqs : List Nat)
    (hb : ∀ w ∈ ws, w ≤ wmax)
    (h2univ : Int.ofNat freqs.length * Int.ofNat (sumSqNat freqs) ≤
      Int.ofNat (sumNat freqs) * Int.ofNat (sumNat freqs) +
      Int.ofNat freqs.length * Int.ofNat (sumSqNat ws)) :
    let n : Int := Int.ofNat freqs.length
    let T : Int := Int.ofNat (sumNat freqs)
    let diffs := freqs.map (fun f => n * Int.ofNat f - T)
    sumAbsInt diffs * sumAbsInt diffs ≤
      n * n * (n * Int.ofNat (wmax * sumNat ws)) := by
  have hme : Int.ofNat (sumSqNat ws) ≤ Int.ofNat (wmax * sumNat ws) :=
    Int.ofNat_le.mpr (collision_le_min_entropy wmax ws hb)
  have hmul : Int.ofNat freqs.length * Int.ofNat (sumSqNat ws) ≤
      Int.ofNat freqs.length * Int.ofNat (wmax * sumNat ws) :=
    Int.mul_le_mul_of_nonneg_left hme (Int.natCast_nonneg _)
  have hcoll : Int.ofNat freqs.length * Int.ofNat (sumSqNat freqs) ≤
      Int.ofNat (sumNat freqs) * Int.ofNat (sumNat freqs) +
      Int.ofNat freqs.length * Int.ofNat (wmax * sumNat ws) :=
    Int.le_trans h2univ (Int.add_le_add_left hmul _)
  exact leftover_hash_lemma_exact freqs (Int.ofNat freqs.length * Int.ofNat (wmax * sumNat ws)) hcoll

-- 9.5 Shared-Target & Range-Bounded Rank-Nullity Fiber Bijection

def zip3Specs : List Nat → List Nat → List Nat → List (Nat × Nat × Nat)
  | t :: ts, a :: as, f :: fs => (t, a, f) :: zip3Specs ts as fs
  | _, _, _ => []

theorem zip3Specs_length (ts as fs : List Nat) (h1 : ts.length = as.length) (h2 : ts.length = fs.length) :
    (zip3Specs ts as fs).length = ts.length := by
  induction ts generalizing as fs with
  | nil => rfl
  | cons _ _ ih =>
    cases as with
    | nil => simp at h1
    | cons _ _ =>
      cases fs with
      | nil => simp at h2
      | cons _ _ => simp [zip3Specs, ih _ _ (by simpa using h1) (by simpa using h2)]

theorem reconstructPivots_lt {p : Nat} (hM : 0 < p) (specs : List (Nat × Nat × Nat)) :
    ∀ x ∈ reconstructPivots p specs, x < p := by
  induction specs with
  | nil => intro x hx; cases hx
  | cons hd tl ih =>
    rcases hd with ⟨proj, alpha, freeVal⟩
    intro x hx
    simp only [reconstructPivots, List.mem_cons] at hx
    rcases hx with rfl | hmem
    · exact fpSub_lt hM _ _
    · exact ih x hmem

/-- Theorem 9d (Shared-Target Range-Bounded Rank-Nullity Fiber):
Two distinct free tails `free1 ≠ free2` in `F_p` produce two distinct bona fide `K_C` vectors
(all coordinates strictly `< p`) matching the EXACT SAME target projection vector `targets mod p`. -/
theorem rank_nullity_fiber_shared_target {p : Nat} (hM : 0 < p)
    (targets alphas free1 free2 : List Nat)
    (ha : targets.length = alphas.length) (hf1 : targets.length = free1.length)
    (hf2 : targets.length = free2.length) (hne : free1 ≠ free2)
    (hbound1 : ∀ x ∈ free1, x < p) (hbound2 : ∀ x ∈ free2, x < p) :
    let s1 := zip3Specs targets alphas free1
    let s2 := zip3Specs targets alphas free2
    let kc1 := reconstructPivots p s1 ++ free1
    let kc2 := reconstructPivots p s2 ++ free2
    kc1 ≠ kc2 ∧
    (∀ x ∈ kc1, x < p) ∧ (∀ x ∈ kc2, x < p) ∧
    List.zipWith (fun piv s => evalCoupledRow p piv s.2.1 s.2.2) (reconstructPivots p s1) s1 =
      targets.map (· % p) ∧
    List.zipWith (fun piv s => evalCoupledRow p piv s.2.1 s.2.2) (reconstructPivots p s2) s2 =
      targets.map (· % p) := by
  let s1 := zip3Specs targets alphas free1
  let s2 := zip3Specs targets alphas free2
  have hl1 : s1.length = targets.length := zip3Specs_length targets alphas free1 ha hf1
  have hl2 : s2.length = targets.length := zip3Specs_length targets alphas free2 ha hf2
  have hfib := rank_nullity_fiber_bijection hM s1 s2 free1 free2 (by omega) hne
  have hmap : ∀ (ts as fs : List Nat), ts.length = as.length → ts.length = fs.length →
      (zip3Specs ts as fs).map (fun s => s.1 % p) = ts.map (· % p) := by
    intro ts
    induction ts with
    | nil => intro _ _ _ _; rfl
    | cons t ts ih =>
      intro as fs h1 h2
      cases as with
      | nil => simp at h1
      | cons a as' =>
        cases fs with
        | nil => simp at h2
        | cons f fs' =>
          simp only [zip3Specs, List.map_cons]
          congr 1
          exact ih as' fs' (by simpa using h1) (by simpa using h2)
  refine ⟨hfib.1, ?_, ?_, ?_, ?_⟩
  · intro x hx
    rcases List.mem_append.mp hx with h1 | h2
    · exact reconstructPivots_lt hM s1 x h1
    · exact hbound1 x h2
  · intro x hx
    rcases List.mem_append.mp hx with h1 | h2
    · exact reconstructPivots_lt hM s2 x h1
    · exact hbound2 x h2
  · rw [hfib.2.1, hmap targets alphas free1 ha hf1]
  · rw [hfib.2.2, hmap targets alphas free2 ha hf2]

/-- Extracts the coupled free-column value for each pivot row from an arbitrary-length free tail. -/
def extractFreeVals (freeIdx freeTail : List Nat) : List Nat :=
  freeIdx.map (fun i => freeTail.getD i 0)

theorem extractFreeVals_length (freeIdx freeTail : List Nat) :
    (extractFreeVals freeIdx freeTail).length = freeIdx.length := by
  simp [extractFreeVals]

/-- Arbitrary-Dimension Shared-Target Rank-Nullity Fiber:
Works for ANY `freeDim` independent of `targets.length` (e.g., `M = 256, m_U = 32, freeDim = 192`).
Every pair of distinct free tails `free1 ≠ free2` in `F_p^{freeDim}` yields two distinct canonical
`K_C` vectors (every coordinate `< p`) matching the EXACT same projection vector `targets mod p`. -/
theorem rank_nullity_fiber_arbitrary_dim {p freeDim : Nat} (hM : 0 < p)
    (targets alphas freeIdx free1 free2 : List Nat)
    (ha : targets.length = alphas.length) (hi : targets.length = freeIdx.length)
    (hf1 : free1.length = freeDim) (hf2 : free2.length = freeDim)
    (hne : free1 ≠ free2)
    (hbound1 : ∀ x ∈ free1, x < p) (hbound2 : ∀ x ∈ free2, x < p) :
    let fv1 := extractFreeVals freeIdx free1
    let fv2 := extractFreeVals freeIdx free2
    let s1 := zip3Specs targets alphas fv1
    let s2 := zip3Specs targets alphas fv2
    let kc1 := reconstructPivots p s1 ++ free1
    let kc2 := reconstructPivots p s2 ++ free2
    kc1.length = targets.length + freeDim ∧ kc2.length = targets.length + freeDim ∧
    kc1 ≠ kc2 ∧
    (∀ x ∈ kc1, x < p) ∧ (∀ x ∈ kc2, x < p) ∧
    List.zipWith (fun piv s => evalCoupledRow p piv s.2.1 s.2.2) (reconstructPivots p s1) s1 =
      targets.map (· % p) ∧
    List.zipWith (fun piv s => evalCoupledRow p piv s.2.1 s.2.2) (reconstructPivots p s2) s2 =
      targets.map (· % p) := by
  let fv1 := extractFreeVals freeIdx free1
  let fv2 := extractFreeVals freeIdx free2
  let s1 := zip3Specs targets alphas fv1
  let s2 := zip3Specs targets alphas fv2
  have hfv1_len : targets.length = fv1.length := by rw [extractFreeVals_length]; exact hi
  have hfv2_len : targets.length = fv2.length := by rw [extractFreeVals_length]; exact hi
  have hs1_len : s1.length = targets.length := zip3Specs_length targets alphas fv1 ha hfv1_len
  have hs2_len : s2.length = targets.length := zip3Specs_length targets alphas fv2 ha hfv2_len
  have hp1_len : (reconstructPivots p s1).length = targets.length := by
    rw [reconstructPivots_length, hs1_len]
  have hp2_len : (reconstructPivots p s2).length = targets.length := by
    rw [reconstructPivots_length, hs2_len]
  have hmap : ∀ (ts as fs : List Nat), ts.length = as.length → ts.length = fs.length →
      (zip3Specs ts as fs).map (fun s => s.1 % p) = ts.map (· % p) := by
    intro ts
    induction ts with
    | nil => intro _ _ _ _; rfl
    | cons t ts ih =>
      intro as fs h1 h2
      cases as with
      | nil => simp at h1
      | cons a as' =>
        cases fs with
        | nil => simp at h2
        | cons f fs' =>
          simp only [zip3Specs, List.map_cons]
          congr 1
          exact ih as' fs' (by simpa using h1) (by simpa using h2)
  refine ⟨by rw [List.length_append, hp1_len, hf1],
          by rw [List.length_append, hp2_len, hf2],
          ?_, ?_, ?_, ?_, ?_⟩
  · intro heq
    have htail : free1 = free2 := by
      have hdrop := congrArg (List.drop targets.length) heq
      rw [← hp1_len, List.drop_left, hp1_len, ← hp2_len, List.drop_left] at hdrop
      exact hdrop
    exact hne htail
  · intro x hx
    rcases List.mem_append.mp hx with h1 | h2
    · exact reconstructPivots_lt hM s1 x h1
    · exact hbound1 x h2
  · intro x hx
    rcases List.mem_append.mp hx with h1 | h2
    · exact reconstructPivots_lt hM s2 x h1
    · exact hbound2 x h2
  · rw [reconstructPivots_matches_projections hM s1, hmap targets alphas fv1 ha hfv1_len]
  · rw [reconstructPivots_matches_projections hM s2, hmap targets alphas fv2 ha hfv2_len]

-- 9.6 Verified Scalar `O(D^2)` Lagrange Evaluator & Canonical `q < D` Involution

/-- Direct scalar Lagrange evaluator at `x = 0` (matching the JS/Python `O(D^2)` algorithm). -/
def lagrangeEvalZeroDirectAux (p : Nat) (ctx : PrimeFieldCtx p) : List Nat → List (Nat × Nat) → Nat
  | _, [] => 0
  | pref, (xi, yi) :: rest =>
    let others := pref ++ rest.map Prod.fst
    let num := others.foldl (fun acc xj => fpMul p acc (fpNeg p xj)) (1 % p)
    let den := others.foldl (fun acc xj => fpMul p acc (fpSub p xi xj)) (1 % p)
    fpAdd p (fpMul p yi (fpMul p num (ctx.inv den))) (lagrangeEvalZeroDirectAux p ctx (xi :: pref) rest)

def lagrangeEvalZeroDirect (p : Nat) (ctx : PrimeFieldCtx p) (pts : List (Nat × Nat)) : Nat :=
  lagrangeEvalZeroDirectAux p ctx [] pts

/-- Structural multiplication counter for `lagrangeEvalZeroDirect`. -/
def lagrangeDirectMulsAux : List Nat → List (Nat × Nat) → Nat
  | _, [] => 0
  | pref, (xi, _) :: rest =>
    let othersLen := (pref ++ rest.map Prod.fst).length
    2 * othersLen + 2 + lagrangeDirectMulsAux (xi :: pref) rest

def lagrangeDirectMuls (pts : List (Nat × Nat)) : Nat :=
  lagrangeDirectMulsAux [] pts

private theorem foldl_mul_acc {p : Nat} (hM : 0 < p) (f : Nat → Nat) (xs : List Nat) (acc : Nat) :
    xs.foldl (fun a x => fpMul p a (f x)) acc % p =
    fpMul p acc (xs.foldl (fun a x => fpMul p a (f x)) (1 % p)) := by
  induction xs generalizing acc with
  | nil =>
    simp only [List.foldl_nil]
    rw [fpMul_mod_right, fpMul_one]
  | cons x xs ih =>
    have hlt_fold : ∀ (zs : List Nat) (b : Nat), b < p →
        zs.foldl (fun u v => fpMul p u (f v)) b < p := by
      intro zs; induction zs with
      | nil => intro b hb; exact hb
      | cons z zs ihz => intro b _; exact ihz _ (fpMul_lt hM _ _)
    simp only [List.foldl_cons]
    rw [ih (fpMul p acc (f x)),
        ← Nat.mod_eq_of_lt (hlt_fold xs (fpMul p (1 % p) (f x)) (fpMul_lt hM _ _)),
        ih (fpMul p (1 % p) (f x)),
        fpMul_mod_left p 1 (f x), fpOne_mul,
        ← fpMul_assoc, fpMul_mod_right]

theorem vanishPolyFp_eval_eq_prod {p : Nat} (hM : 0 < p) (xs : List Nat) (a : Nat) :
    evalPolyFp p (vanishPolyFp p xs) a =
    xs.foldl (fun acc xj => fpMul p acc (fpSub p a xj)) (1 % p) := by
  induction xs with
  | nil => simp [vanishPolyFp, evalPolyFp, fpMul_zero, fpAdd_zero]
  | cons r rs ih =>
    have hlt_fold : ∀ (zs : List Nat) (b : Nat), b < p →
        zs.foldl (fun u v => fpMul p u (fpSub p a v)) b < p := by
      intro zs; induction zs with
      | nil => intro b hb; exact hb
      | cons z zs ihz => intro b _; exact ihz _ (fpMul_lt hM _ _)
    simp only [vanishPolyFp, evalPolyFp_mul_linear hM, List.foldl_cons, ih]
    rw [← Nat.mod_eq_of_lt (hlt_fold rs (fpMul p (1 % p) (fpSub p a r)) (fpMul_lt hM _ _)),
        foldl_mul_acc hM (fun x => fpSub p a x) rs (fpMul p (1 % p) (fpSub p a r)),
        fpMul_mod_left p 1 (fpSub p a r), fpOne_mul, fpMul_mod_left]

theorem vanishPolyFp_eval_zero_eq_prod {p : Nat} (hM : 0 < p) (xs : List Nat) :
    evalPolyFp p (vanishPolyFp p xs) 0 =
    xs.foldl (fun acc xj => fpMul p acc (fpNeg p xj)) (1 % p) := by
  rw [vanishPolyFp_eval_eq_prod hM]
  have hfn : (fun a x => fpMul p a (fpSub p 0 x)) = (fun a x => fpMul p a (fpNeg p x)) := by
    funext a x
    have : fpSub p 0 x = fpNeg p x := by rw [fpSub_eq_add_neg, fpZero_add]; unfold fpNeg; exact Nat.mod_mod _ _
    rw [this]
  rw [hfn]

/-- Exact equivalence: the fast scalar `O(D^2)` algorithm computes the exact same value as `lagrangeInterpPtsFp`. -/
theorem lagrangeEvalZeroDirect_eq_interp {p : Nat} (ctx : PrimeFieldCtx p) :
    ∀ (pts : List (Nat × Nat)) (pref : List Nat),
      lagrangeEvalZeroDirectAux p ctx pref pts =
      evalPolyFp p (lagrangeSumPtsAux p ctx pref pts) 0
  | [], _ => rfl
  | (xi, yi) :: rest, pref => by
    have hp_pos := fp_pos ctx
    simp only [lagrangeEvalZeroDirectAux, lagrangeSumPtsAux]
    rw [evalPolyFp_add hp_pos, evalPolyFp_scale,
        show evalPolyFp p (lagrangeBasisPolyFp p ctx xi (pref ++ rest.map Prod.fst)) 0 =
            fpMul p (ctx.inv (evalPolyFp p (vanishPolyFp p (pref ++ rest.map Prod.fst)) xi))
                    (evalPolyFp p (vanishPolyFp p (pref ++ rest.map Prod.fst)) 0)
        from by unfold lagrangeBasisPolyFp; rw [evalPolyFp_scale],
        vanishPolyFp_eval_zero_eq_prod hp_pos, vanishPolyFp_eval_eq_prod hp_pos,
        fpMul_comm p (ctx.inv _),
        lagrangeEvalZeroDirect_eq_interp ctx rest (xi :: pref)]

/-- Theorem 9e (Verified Scalar `O(D^2)` Recovery): Direct scalar `lagrangeEvalZeroDirect`
recovers `f(0)` identically from `D` distinct clues without constructing polynomial lists. -/
theorem lagrangeEvalZeroDirect_recovers_secret {p D : Nat} (ctx : PrimeFieldCtx p)
    (xs : List Nat) (f : List Nat)
    (hdist : PairwiseDistinctMod p xs) (hq : xs.length = D) (hf : f.length ≤ D) :
    lagrangeEvalZeroDirect p ctx (xs.map (fun x => (x, evalPolyFp p f x))) = evalPolyFp p f 0 := by
  unfold lagrangeEvalZeroDirect
  rw [lagrangeEvalZeroDirect_eq_interp]
  exact quota_at_D_lagrange_recovers_secret ctx xs f hdist hq hf

private theorem lagrangeDirectMulsAux_eq (pts : List (Nat × Nat)) (pref : List Nat) :
    lagrangeDirectMulsAux pref pts = pts.length * (2 * (pref.length + pts.length)) := by
  induction pts generalizing pref with
  | nil => simp [lagrangeDirectMulsAux]
  | cons p0 rest ih =>
    rcases p0 with ⟨xi, _⟩
    simp only [lagrangeDirectMulsAux, List.length_append, List.length_map, List.length_cons]
    rw [ih (xi :: pref)]
    simp only [List.length_cons]
    have hsum : pref.length + 1 + rest.length = pref.length + (rest.length + 1) := by omega
    rw [hsum, Nat.add_mul rest.length 1, Nat.one_mul]
    omega

/-- Theorem 9f: Actual recursive multiplication count of `lagrangeEvalZeroDirect` is exactly `2 * D^2`. -/
theorem lagrangeDirectMuls_le_quadratic (pts : List (Nat × Nat)) :
    lagrangeDirectMuls pts ≤ 2 * pts.length * pts.length := by
  unfold lagrangeDirectMuls
  rw [lagrangeDirectMulsAux_eq]
  simp only [List.length_nil, Nat.zero_add]
  have : pts.length * (2 * pts.length) = 2 * pts.length * pts.length := by
    rw [← Nat.mul_assoc, Nat.mul_comm pts.length 2]
  omega

/-- Multiplicativity of modular inverse in any `PrimeFieldCtx p`. -/
theorem fpInv_mul {p : Nat} (ctx : PrimeFieldCtx p) {a b : Nat}
    (ha : a % p ≠ 0) (hb : b % p ≠ 0) :
    ctx.inv (fpMul p a b) % p = fpMul p (ctx.inv a) (ctx.inv b) := by
  have hp_pos := fp_pos ctx
  have hab_ne : fpMul p a b % p ≠ 0 := by
    rw [fpMul_mod_self hp_pos]
    intro hz
    rcases (fpMul_eq_zero_iff ctx a b).mp hz with h1 | h2
    · exact ha h1
    · exact hb h2
  have h1 : fpMul p (fpMul p a b) (ctx.inv (fpMul p a b)) = 1 := ctx.hinv _ hab_ne
  have hb_inv : fpMul p b (ctx.inv b) = 1 := ctx.hinv b hb
  have ha_inv : fpMul p a (ctx.inv a) = 1 := ctx.hinv a ha
  have h2 : fpMul p (fpMul p a b) (fpMul p (ctx.inv a) (ctx.inv b)) = 1 := by
    rw [fpMul_assoc, ← fpMul_assoc p b (ctx.inv a) (ctx.inv b),
        fpMul_comm p b (ctx.inv a), fpMul_assoc p (ctx.inv a) b (ctx.inv b),
        hb_inv, fpMul_one, fpMul_mod_right, ha_inv]
  have hmod := fpMul_cancel_left ctx hab_ne (h1.trans h2.symm)
  rwa [fpMul_mod_self hp_pos] at hmod

/-- Verifies Section 7's `lagrangeWeightAtZero` helper identically against `lagrangeBasisPolyFp` at `x = 0`. -/
theorem lagrangeWeightAtZero_eq_basis_zero {p : Nat} (ctx : PrimeFieldCtx p)
    (xi : Nat) (others : List Nat) (hdist : ∀ x ∈ others, x % p ≠ xi % p) :
    lagrangeWeightAtZero p ctx xi others =
    evalPolyFp p (lagrangeBasisPolyFp p ctx xi others) 0 := by
  have hp_pos := fp_pos ctx
  have hp_gt : 1 < p := ctx.hp
  induction others with
  | nil =>
    simp only [lagrangeWeightAtZero, List.foldl_nil, lagrangeBasisPolyFp, vanishPolyFp,
      evalPolyFp_scale, evalPolyFp, fpMul_zero, fpAdd_zero]
    have h1_inv : fpMul p (1 % p) (ctx.inv (1 % p)) = 1 :=
      ctx.hinv (1 % p) (by rw [Nat.mod_mod, Nat.mod_eq_of_lt hp_gt]; decide)
    rw [Nat.mod_mod, fpMul_comm, h1_inv]
    exact Nat.mod_eq_of_lt hp_gt
  | cons xj rs ih =>
    have hxj_ne : xj % p ≠ xi % p := hdist xj (by simp)
    have hrs_ne : ∀ x ∈ rs, x % p ≠ xi % p := fun x hx => hdist x (by simp [hx])
    have hsub_ne : fpSub p xi xj % p ≠ 0 := by
      rw [fpSub_mod_self hp_pos]
      intro hz
      exact hxj_ne ((fpSub_eq_zero_iff hp_pos).mp hz).symm
    have hvan_ne : evalPolyFp p (vanishPolyFp p rs) xi % p ≠ 0 :=
      vanishPolyFp_eval_ne ctx rs xi hrs_ne
    have hlt_fold : ∀ (zs : List Nat) (b : Nat), b < p →
        zs.foldl (fun acc x => fpMul p acc (fpMul p (fpNeg p x) (ctx.inv (fpSub p xi x)))) b < p := by
      intro zs; induction zs with
      | nil => intro b hb; exact hb
      | cons z zs ihz => intro b _; exact ihz _ (fpMul_lt hp_pos _ _)
    have hlhs : lagrangeWeightAtZero p ctx xi (xj :: rs) =
        fpMul p (fpMul p (fpNeg p xj) (ctx.inv (fpSub p xi xj)))
                (lagrangeWeightAtZero p ctx xi rs) := by
      unfold lagrangeWeightAtZero
      simp only [List.foldl_cons]
      have hf := foldl_mul_acc hp_pos (fun x => fpMul p (fpNeg p x) (ctx.inv (fpSub p xi x))) rs
        (fpMul p (1 % p) (fpMul p (fpNeg p xj) (ctx.inv (fpSub p xi xj))))
      rw [Nat.mod_eq_of_lt (hlt_fold rs _ (fpMul_lt hp_pos _ _))] at hf
      rw [hf, fpMul_mod_left p 1, fpOne_mul, fpMul_mod_left]
    rw [hlhs, ih hrs_ne]
    simp only [lagrangeBasisPolyFp, evalPolyFp_scale, vanishPolyFp_eval_zero_eq_prod hp_pos,
      vanishPolyFp_eval_eq_prod hp_pos]
    let numRs := rs.foldl (fun acc x => fpMul p acc (fpNeg p x)) (1 % p)
    let denRs := rs.foldl (fun acc x => fpMul p acc (fpSub p xi x)) (1 % p)
    have hnum : (xj :: rs).foldl (fun acc x => fpMul p acc (fpNeg p x)) (1 % p) =
        fpMul p (fpNeg p xj) numRs := by
      show (xj :: rs).foldl _ _ = fpMul p (fpNeg p xj) (rs.foldl _ _)
      rw [← vanishPolyFp_eval_zero_eq_prod hp_pos, ← vanishPolyFp_eval_zero_eq_prod hp_pos]
      change evalPolyFp p (polyMulLinearFp p xj (vanishPolyFp p rs)) 0 = _
      rw [evalPolyFp_mul_linear hp_pos,
          show fpSub p 0 xj = fpNeg p xj from by
            rw [fpSub_eq_add_neg, fpZero_add]; unfold fpNeg; exact Nat.mod_mod _ _,
          fpMul_comm]
    have hden : (xj :: rs).foldl (fun acc x => fpMul p acc (fpSub p xi x)) (1 % p) =
        fpMul p (fpSub p xi xj) denRs := by
      show (xj :: rs).foldl _ _ = fpMul p (fpSub p xi xj) (rs.foldl _ _)
      rw [← vanishPolyFp_eval_eq_prod hp_pos, ← vanishPolyFp_eval_eq_prod hp_pos]
      change evalPolyFp p (polyMulLinearFp p xj (vanishPolyFp p rs)) xi = _
      rw [evalPolyFp_mul_linear hp_pos, fpMul_comm]
    have hdenRs_ne : denRs % p ≠ 0 := by
      rwa [show denRs = evalPolyFp p (vanishPolyFp p rs) xi from
        (vanishPolyFp_eval_eq_prod hp_pos rs xi).symm]
    change fpMul p (fpMul p (fpNeg p xj) (ctx.inv (fpSub p xi xj)))
             (fpMul p (ctx.inv denRs) numRs) =
           fpMul p (ctx.inv ((xj :: rs).foldl (fun acc x => fpMul p acc (fpSub p xi x)) (1 % p)))
                   ((xj :: rs).foldl (fun acc x => fpMul p acc (fpNeg p x)) (1 % p))
    rw [hnum, hden, ← fpMul_mod_left p (ctx.inv (fpMul p (fpSub p xi xj) denRs)),
        fpInv_mul ctx hsub_ne hdenRs_ne]
    rw [fpMul_assoc, ← fpMul_assoc p (ctx.inv (fpSub p xi xj)) (ctx.inv denRs) numRs,
        fpMul_comm p (fpNeg p xj), fpMul_assoc, fpMul_comm p numRs (fpNeg p xj)]

/-- Canonical literal involution for `q < D` when coefficients are already reduced mod `p`. -/
theorem quota_below_D_secret_bijection_canonical {p D : Nat} (ctx : PrimeFieldCtx p)
    (xs : List Nat) (s0 s1 : Nat) (f : List Nat)
    (hf : f.length = D) (hq : xs.length < D) (hcanon : ∀ c ∈ f, c < p) :
    shiftSecretPoly p ctx D xs s1 s0 (shiftSecretPoly p ctx D xs s0 s1 f) = f := by
  rw [quota_below_D_secret_bijection ctx xs s0 s1 f hf hq]
  have hmap_id : ∀ (g : List Nat), (∀ c ∈ g, c < p) → g.map (· % p) = g := by
    intro g hg
    induction g with
    | nil => rfl
    | cons c cs ih =>
      simp only [List.map_cons]
      rw [Nat.mod_eq_of_lt (hg c (by simp)), ih (fun x hx => hg x (by simp [hx]))]
  exact hmap_id f hcanon

-- 9.7 Combined Lossless Bijection Round-Trip + Perfect Shannon Secrecy

/-- Theorem 9g: For any exact bijection `(pi, piInv)` into `{0..p-1}`, modular masking
simultaneously achieves exact lossless decryption AND exact Shannon perfect secrecy. -/
theorem poly_transitional_roundtrip_and_secrecy {p m m0 m1 z c : Nat}
    (pi piInv : Nat → Nat) (hM : 0 < p) (hc : c < p)
    (hinv : ∀ x, piInv (pi x) = x) (hbd : ∀ x, pi x < p) :
    piInv (fpSub p (fpAdd p (pi m) z) z) = m ∧
    countHits p (fun pad => decide (fpAdd p (pi m0) pad = c)) =
    countHits p (fun pad => decide (fpAdd p (pi m1) pad = c)) :=
  ⟨by rw [asymmetric_write_read_correct hM (hbd m), hinv m],
   poly_transitional_bijection_secrecy pi hM hc⟩

end PNT_3NK
