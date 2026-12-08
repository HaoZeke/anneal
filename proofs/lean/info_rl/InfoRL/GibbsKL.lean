import Mathlib

/-!
# Gibbs-KL self-calibrated temperature duality and affine scale invariance

Gibbs tilt of a strictly positive prior, the Donsker–Varadhan / Gibbs variational lower
bound with exact equality at the tilt, the KL-ball dual bound on expected energy, and
invariance of the tilt (and its KL to the prior) under affine energy rescaling with
the compensating inverse temperature `β / α`.
-/

namespace InfoRL.GibbsKL

open Finset

variable {ι : Type*} [Fintype ι]

/-- Partition function `Z = ∑ i, p₀ i * exp (-β * e i)`. -/
noncomputable def Z (p₀ e : ι → ℝ) (β : ℝ) : ℝ := ∑ i, p₀ i * Real.exp (-β * e i)

/-- Log-partition function. -/
noncomputable def logZ (p₀ e : ι → ℝ) (β : ℝ) : ℝ := Real.log (Z p₀ e β)

/-- Gibbs tilt of `p₀` by energies `e` at inverse temperature `β`. -/
noncomputable def gibbsTilt (p₀ e : ι → ℝ) (β : ℝ) (i : ι) : ℝ :=
  p₀ i * Real.exp (-β * e i) / Z p₀ e β

/-- Kullback–Leibler divergence with the convention `0 · log 0 = 0`. -/
noncomputable def klDiv (q p : ι → ℝ) : ℝ :=
  ∑ i, if q i = 0 then 0 else q i * Real.log (q i / p i)

section Positivity

variable [Nonempty ι]

lemma Z_pos (p₀ e : ι → ℝ) (β : ℝ) (hp₀ : ∀ i, 0 < p₀ i) : 0 < Z p₀ e β :=
  Finset.sum_pos (fun i _ => mul_pos (hp₀ i) (Real.exp_pos _)) Finset.univ_nonempty

theorem gibbsTilt_pos (p₀ e : ι → ℝ) (β : ℝ) (hp₀ : ∀ i, 0 < p₀ i) (i : ι) :
    0 < gibbsTilt p₀ e β i :=
  div_pos (mul_pos (hp₀ i) (Real.exp_pos _)) (Z_pos p₀ e β hp₀)

theorem gibbsTilt_sum_one (p₀ e : ι → ℝ) (β : ℝ) (hp₀ : ∀ i, 0 < p₀ i) :
    ∑ i, gibbsTilt p₀ e β i = 1 := by
  unfold gibbsTilt
  rw [← Finset.sum_div]
  exact div_self (Z_pos p₀ e β hp₀).ne'

end Positivity

/-- **Gibbs' inequality**, from `Real.log x ≤ x - 1`. -/
theorem klDiv_nonneg (q p : ι → ℝ) (hq : ∀ i, 0 ≤ q i) (hq1 : ∑ i, q i = 1)
    (hp : ∀ i, 0 < p i) (hp1 : ∑ i, p i = 1) : 0 ≤ klDiv q p := by
  have hterm : ∀ i, q i - p i ≤ if q i = 0 then 0 else q i * Real.log (q i / p i) := by
    intro i
    split_ifs with h
    · rw [h]; linarith [hp i]
    · have hqi : 0 < q i := lt_of_le_of_ne (hq i) (Ne.symm h)
      have hlog := Real.log_le_sub_one_of_pos (div_pos (hp i) hqi)
      rw [Real.log_div (hp i).ne' hqi.ne'] at hlog
      rw [Real.log_div hqi.ne' (hp i).ne']
      have : q i * (Real.log (p i) - Real.log (q i)) ≤ q i * (p i / q i - 1) :=
        mul_le_mul_of_nonneg_left hlog hqi.le
      have hcancel : q i * (p i / q i) = p i := by field_simp
      rw [mul_sub, mul_sub, hcancel] at this
      linarith
  calc (0 : ℝ) = ∑ i, (q i - p i) := by rw [Finset.sum_sub_distrib, hq1, hp1, sub_self]
    _ ≤ klDiv q p := Finset.sum_le_sum fun i _ => hterm i

section Variational

variable [Nonempty ι]

/-- Exact decomposition `KL(q ‖ tilt) = KL(q ‖ p₀) + β ⟨q, e⟩ + log Z`. -/
lemma klDiv_gibbsTilt_eq (p₀ e q : ι → ℝ) (β : ℝ) (hp₀ : ∀ i, 0 < p₀ i)
    (hq : ∀ i, 0 ≤ q i) (hq1 : ∑ i, q i = 1) :
    klDiv q (gibbsTilt p₀ e β) = klDiv q p₀ + β * ∑ i, q i * e i + logZ p₀ e β := by
  have hZ := Z_pos p₀ e β hp₀
  have hterm : ∀ i, (if q i = 0 then 0 else q i * Real.log (q i / gibbsTilt p₀ e β i)) =
      (if q i = 0 then 0 else q i * Real.log (q i / p₀ i)) + β * (q i * e i) +
        logZ p₀ e β * q i := by
    intro i
    split_ifs with h
    · simp [h]
    · have hqi : 0 < q i := lt_of_le_of_ne (hq i) (Ne.symm h)
      have hpi := hp₀ i
      have hexp := Real.exp_pos (-β * e i)
      unfold gibbsTilt logZ
      rw [Real.log_div hqi.ne' (div_pos (mul_pos hpi hexp) hZ).ne', Real.log_div hqi.ne' hpi.ne',
        Real.log_div (mul_pos hpi hexp).ne' hZ.ne', Real.log_mul hpi.ne' hexp.ne',
        Real.log_exp]
      ring
  unfold klDiv
  rw [Finset.sum_congr rfl fun i _ => hterm i, Finset.sum_add_distrib, Finset.sum_add_distrib,
    ← Finset.mul_sum, ← Finset.mul_sum, hq1, mul_one]

/-- **Theorem 2a (Gibbs variational lower bound).** -/
theorem gibbs_variational_lower_bound (p₀ e q : ι → ℝ) (β : ℝ) (hp₀ : ∀ i, 0 < p₀ i)
    (_hp₀1 : ∑ i, p₀ i = 1) (hq : ∀ i, 0 ≤ q i) (hq1 : ∑ i, q i = 1) (hβ : 0 < β) :
    ∑ i, q i * e i + (1 / β) * klDiv q p₀ ≥ -(1 / β) * logZ p₀ e β := by
  have hkl := klDiv_nonneg q (gibbsTilt p₀ e β) hq hq1 (gibbsTilt_pos p₀ e β hp₀)
    (gibbsTilt_sum_one p₀ e β hp₀)
  rw [klDiv_gibbsTilt_eq p₀ e q β hp₀ hq hq1] at hkl
  have key : ∑ i, q i * e i + (1 / β) * klDiv q p₀ + (1 / β) * logZ p₀ e β =
      (1 / β) * (klDiv q p₀ + β * ∑ i, q i * e i + logZ p₀ e β) := by
    field_simp
    ring
  have : 0 ≤ (1 / β) * (klDiv q p₀ + β * ∑ i, q i * e i + logZ p₀ e β) :=
    mul_nonneg (by positivity) hkl
  linarith

omit [Nonempty ι] in
lemma klDiv_self (p : ι → ℝ) (hp : ∀ i, 0 < p i) : klDiv p p = 0 := by
  unfold klDiv
  refine Finset.sum_eq_zero fun i _ => ?_
  simp [(hp i).ne', div_self]

/-- **Theorem 2a (equality case).** The bound is attained exactly at the Gibbs tilt. -/
theorem gibbs_variational_eq (p₀ e : ι → ℝ) (β : ℝ) (hp₀ : ∀ i, 0 < p₀ i) (hβ : 0 < β) :
    ∑ i, gibbsTilt p₀ e β i * e i + (1 / β) * klDiv (gibbsTilt p₀ e β) p₀ =
      -(1 / β) * logZ p₀ e β := by
  have h := klDiv_gibbsTilt_eq p₀ e (gibbsTilt p₀ e β) β hp₀
    (fun i => (gibbsTilt_pos p₀ e β hp₀ i).le) (gibbsTilt_sum_one p₀ e β hp₀)
  rw [klDiv_self _ (gibbsTilt_pos p₀ e β hp₀)] at h
  have hkl : klDiv (gibbsTilt p₀ e β) p₀ =
      -(β * ∑ i, gibbsTilt p₀ e β i * e i) - logZ p₀ e β := by linarith
  rw [hkl]
  field_simp
  ring

/-- **Theorem 2b (KL-ball dual bound).** Any `q` within KL radius `ε` of the prior has
expected energy at least `-(ε + log Z_β) / β`, for every `β > 0`. -/
theorem gibbs_kl_dual_bound (p₀ e q : ι → ℝ) (β ε : ℝ) (hp₀ : ∀ i, 0 < p₀ i)
    (hp₀1 : ∑ i, p₀ i = 1) (hq : ∀ i, 0 ≤ q i) (hq1 : ∑ i, q i = 1) (hβ : 0 < β)
    (hε : klDiv q p₀ ≤ ε) :
    ∑ i, q i * e i ≥ -(ε + logZ p₀ e β) / β := by
  have h := gibbs_variational_lower_bound p₀ e q β hp₀ hp₀1 hq hq1 hβ
  have h2 : (1 / β) * klDiv q p₀ ≤ (1 / β) * ε :=
    mul_le_mul_of_nonneg_left hε (by positivity)
  have h3 : -(ε + logZ p₀ e β) / β = -(1 / β) * logZ p₀ e β - (1 / β) * ε := by ring
  rw [h3]
  linarith

omit [Nonempty ι] in
/-- **Theorem 2c (affine scale invariance).** Under `e' = α e + γ` with `α > 0`, the tilt at
inverse temperature `β / α` coincides with the tilt of `e` at `β`, and so does its KL to the
prior: the KL-calibrated temperature transforms covariantly and Metropolis acceptance is
unit-free. -/
theorem gibbs_affine_scale_invariance (p₀ e : ι → ℝ) (α γ β : ℝ) (hα : 0 < α) :
    gibbsTilt p₀ (fun i => α * e i + γ) (β / α) = gibbsTilt p₀ e β ∧
      klDiv (gibbsTilt p₀ (fun i => α * e i + γ) (β / α)) p₀ = klDiv (gibbsTilt p₀ e β) p₀ := by
  have hexp : ∀ i, Real.exp (-(β / α) * (α * e i + γ)) =
      Real.exp (-β * e i) * Real.exp (-(β / α) * γ) := by
    intro i
    rw [← Real.exp_add]
    congr 1
    field_simp
    ring
  have hZ : Z p₀ (fun i => α * e i + γ) (β / α) = Z p₀ e β * Real.exp (-(β / α) * γ) := by
    unfold Z
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [hexp]
    ring
  have htilt : gibbsTilt p₀ (fun i => α * e i + γ) (β / α) = gibbsTilt p₀ e β := by
    funext i
    unfold gibbsTilt
    rw [hZ, hexp, ← mul_assoc]
    exact mul_div_mul_right _ _ (Real.exp_pos _).ne'
  exact ⟨htilt, by rw [htilt]⟩

end Variational

end InfoRL.GibbsKL
