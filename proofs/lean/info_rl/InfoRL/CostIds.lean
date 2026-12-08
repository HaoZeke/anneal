import Mathlib

/-!
# Cost-Normalized Information-Directed Sampling (C-IDS)

Expected regret, cost, and information gain of a randomized policy `π` over a finite
action set, the cost-weighted information ratio, a budget-constrained cumulative
regret bound, and invariance of the ratio ordering under changes of cost and reward units.
-/

namespace InfoRL.CostIds

open Finset

variable {α : Type*} [Fintype α]

/-- Expected regret `∑ a, π a * Δ a`. -/
def expectedRegret (π Δ : α → ℝ) : ℝ := ∑ a, π a * Δ a

/-- Expected cost `∑ a, π a * c a`. -/
def expectedCost (π c : α → ℝ) : ℝ := ∑ a, π a * c a

/-- Expected information gain `∑ a, π a * g a`. -/
def expectedGain (π g : α → ℝ) : ℝ := ∑ a, π a * g a

/-- Cost-weighted information ratio `Δ(π)² / (c(π) · g(π))`. -/
noncomputable def costInfoRatio (π Δ c g : α → ℝ) : ℝ :=
  (expectedRegret π Δ) ^ 2 / (expectedCost π c * expectedGain π g)

lemma expectedCost_pos (π c : α → ℝ) (hπ : ∀ a, 0 ≤ π a) (hπ1 : ∑ a, π a = 1)
    (hc : ∀ a, 0 < c a) : 0 < expectedCost π c := by
  unfold expectedCost
  obtain ⟨a, ha⟩ : ∃ a, π a ≠ 0 := by
    by_contra h
    push Not at h
    simp [h] at hπ1
  have hpos : 0 < π a * c a := mul_pos (lt_of_le_of_ne (hπ a) (Ne.symm ha)) (hc a)
  calc 0 < π a * c a := hpos
    _ ≤ ∑ b, π b * c b :=
      Finset.single_le_sum (f := fun b => π b * c b)
        (fun b _ => mul_nonneg (hπ b) (hc b).le) (Finset.mem_univ a)

lemma expectedGain_nonneg (π g : α → ℝ) (hπ : ∀ a, 0 ≤ π a) (hg : ∀ a, 0 ≤ g a) :
    0 ≤ expectedGain π g :=
  Finset.sum_nonneg fun a _ => mul_nonneg (hπ a) (hg a)

lemma expectedRegret_nonneg (π Δ : α → ℝ) (hπ : ∀ a, 0 ≤ π a) (hΔ : ∀ a, 0 ≤ Δ a) :
    0 ≤ expectedRegret π Δ :=
  Finset.sum_nonneg fun a _ => mul_nonneg (hπ a) (hΔ a)

lemma costInfoRatio_nonneg (π Δ c g : α → ℝ) (hπ : ∀ a, 0 ≤ π a) (hπ1 : ∑ a, π a = 1)
    (hc : ∀ a, 0 < c a) (hg : ∀ a, 0 ≤ g a) : 0 ≤ costInfoRatio π Δ c g := by
  unfold costInfoRatio
  exact div_nonneg (sq_nonneg _)
    (mul_nonneg (expectedCost_pos π c hπ hπ1 hc).le (expectedGain_nonneg π g hπ hg))

/-! ## Theorem 1: budget-constrained regret bound -/

/-- **Theorem 1 (C-IDS budget regret bound).** If every step satisfies
`R t ^ 2 ≤ Ψ * C t * G t`, total cost is at most `B` and total information gain is at
most `H₀`, then cumulative regret is at most `√(Ψ · B · H₀)`. -/
theorem cids_budget_regret_bound (T : ℕ) (R C G : Fin T → ℝ) (Ψ B H₀ : ℝ)
    (hR : ∀ t, 0 ≤ R t) (hC : ∀ t, 0 < C t) (hG : ∀ t, 0 ≤ G t) (hΨ : 0 ≤ Ψ)
    (hratio : ∀ t, (R t) ^ 2 ≤ Ψ * C t * G t)
    (hB : ∑ t, C t ≤ B) (hH : ∑ t, G t ≤ H₀) (_hB0 : 0 ≤ B) (_hH0 : 0 ≤ H₀) :
    ∑ t, R t ≤ Real.sqrt (Ψ * B * H₀) := by
  set f : Fin T → ℝ := fun t => Real.sqrt (Ψ * C t)
  set g : Fin T → ℝ := fun t => Real.sqrt (G t)
  have hΨC : ∀ t, 0 ≤ Ψ * C t := fun t => mul_nonneg hΨ (hC t).le
  have hstep : ∀ t, R t ≤ f t * g t := by
    intro t
    have h1 : f t * g t = Real.sqrt (Ψ * C t * G t) := by
      simp only [f, g]
      rw [← Real.sqrt_mul (hΨC t)]
    rw [h1, ← Real.sqrt_sq (hR t)]
    exact Real.sqrt_le_sqrt (hratio t)
  have hsumR : 0 ≤ ∑ t, R t := Finset.sum_nonneg fun t _ => hR t
  have hle : ∑ t, R t ≤ ∑ t, f t * g t := Finset.sum_le_sum fun t _ => hstep t
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ f g
  have hf2 : ∀ t, f t ^ 2 = Ψ * C t := fun t => Real.sq_sqrt (hΨC t)
  have hg2 : ∀ t, g t ^ 2 = G t := fun t => Real.sq_sqrt (hG t)
  simp only [hf2, hg2, ← Finset.mul_sum] at hcs
  have hsumC : 0 ≤ ∑ t, C t := Finset.sum_nonneg fun t _ => (hC t).le
  have hsumG : 0 ≤ ∑ t, G t := Finset.sum_nonneg fun t _ => hG t
  have hsq : (∑ t, R t) ^ 2 ≤ Ψ * B * H₀ := by
    calc (∑ t, R t) ^ 2 ≤ (∑ t, f t * g t) ^ 2 := pow_le_pow_left₀ hsumR hle 2
      _ ≤ Ψ * (∑ t, C t) * ∑ t, G t := hcs
      _ ≤ Ψ * B * H₀ := by
        apply mul_le_mul (mul_le_mul_of_nonneg_left hB hΨ) hH hsumG
        exact mul_nonneg hΨ (hsumC.trans hB)
  exact (le_abs_self _).trans (Real.abs_le_sqrt hsq)

/-! ## Scale invariance -/

lemma expectedCost_smul (π c : α → ℝ) (a : ℝ) :
    expectedCost π (a • c) = a * expectedCost π c := by
  unfold expectedCost
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [Pi.smul_apply, smul_eq_mul]
  ring

lemma expectedRegret_smul (π Δ : α → ℝ) (a : ℝ) :
    expectedRegret π (a • Δ) = a * expectedRegret π Δ := by
  unfold expectedRegret
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [Pi.smul_apply, smul_eq_mul]
  ring

/-- Rescaling cost units `c ↦ a • c` rescales the ratio by `1 / a`. -/
theorem cids_cost_scale_equiv (π Δ c g : α → ℝ) (a : ℝ) (_ha : 0 < a) :
    costInfoRatio π Δ (a • c) g = (1 / a) * costInfoRatio π Δ c g := by
  unfold costInfoRatio
  rw [expectedCost_smul]
  ring

/-- Rescaling reward units `Δ ↦ γ • Δ` rescales the ratio by `γ ^ 2`. -/
theorem cids_regret_scale_equiv (π Δ c g : α → ℝ) (γ : ℝ) (_hγ : 0 < γ) :
    costInfoRatio π (γ • Δ) c g = γ ^ 2 * costInfoRatio π Δ c g := by
  unfold costInfoRatio
  rw [expectedRegret_smul]
  ring

/-- The ordering of policies by cost-weighted information ratio (hence the set of
minimizers over the simplex) is invariant to simultaneous changes of cost and reward units. -/
theorem cids_argmin_invariant (π π' Δ c g : α → ℝ) (a γ : ℝ) (ha : 0 < a) (hγ : 0 < γ) :
    costInfoRatio π (γ • Δ) (a • c) g ≤ costInfoRatio π' (γ • Δ) (a • c) g ↔
      costInfoRatio π Δ c g ≤ costInfoRatio π' Δ c g := by
  rw [cids_cost_scale_equiv _ _ _ _ _ ha, cids_cost_scale_equiv _ _ _ _ _ ha,
    cids_regret_scale_equiv _ _ _ _ _ hγ, cids_regret_scale_equiv _ _ _ _ _ hγ,
    mul_le_mul_iff_right₀ (by positivity), mul_le_mul_iff_right₀ (by positivity)]

/-- Policy `π` minimizes the ratio over the probability simplex. -/
def IsRatioMinimizer (π Δ c g : α → ℝ) : Prop :=
  (∀ a, 0 ≤ π a) ∧ (∑ a, π a = 1) ∧
    ∀ π' : α → ℝ, (∀ a, 0 ≤ π' a) → ∑ a, π' a = 1 →
      costInfoRatio π Δ c g ≤ costInfoRatio π' Δ c g

/-- The C-IDS minimizer is invariant to cost units and reward units. -/
theorem cids_minimizer_invariant (π Δ c g : α → ℝ) (a γ : ℝ) (ha : 0 < a) (hγ : 0 < γ) :
    IsRatioMinimizer π (γ • Δ) (a • c) g ↔ IsRatioMinimizer π Δ c g := by
  unfold IsRatioMinimizer
  constructor
  · rintro ⟨h0, h1, h⟩
    exact ⟨h0, h1, fun π' h0' h1' => (cids_argmin_invariant π π' Δ c g a γ ha hγ).1 (h π' h0' h1')⟩
  · rintro ⟨h0, h1, h⟩
    exact ⟨h0, h1, fun π' h0' h1' => (cids_argmin_invariant π π' Δ c g a γ ha hγ).2 (h π' h0' h1')⟩

/-! ## Exact two-arm closed form -/

/-- Two-arm mixture: play arm `0` with probability `p`, arm `1` with probability `1 - p`. -/
def twoArm (p : ℝ) : Fin 2 → ℝ := ![p, 1 - p]

lemma twoArm_nonneg (p : ℝ) (hp0 : 0 ≤ p) (hp1 : p ≤ 1) : ∀ a, 0 ≤ twoArm p a := by
  intro a
  fin_cases a <;> simp [twoArm] <;> linarith

lemma twoArm_sum (p : ℝ) : ∑ a, twoArm p a = 1 := by
  simp [twoArm, Fin.sum_univ_two]

/-- **Exact 2-arm closed-form ratio identity.** -/
theorem cids_two_arm_closed_form (p : ℝ) (Δ c g : Fin 2 → ℝ) :
    costInfoRatio (twoArm p) Δ c g =
      (p * Δ 0 + (1 - p) * Δ 1) ^ 2 /
        ((p * c 0 + (1 - p) * c 1) * (p * g 0 + (1 - p) * g 1)) := by
  simp [costInfoRatio, expectedRegret, expectedCost, expectedGain, twoArm, Fin.sum_univ_two]

/-- **2-arm optimality check.** If arm `0` has zero regret and positive cost and gain, the pure
policy `p = 1` attains ratio `0`, which is the global minimum over all mixtures `p ∈ [0,1]`. -/
theorem cids_two_arm_optimal_of_zero_regret (Δ c g : Fin 2 → ℝ)
    (hc : ∀ a, 0 < c a) (hg : ∀ a, 0 ≤ g a) (hΔ0 : Δ 0 = 0) :
    costInfoRatio (twoArm 1) Δ c g = 0 ∧
      ∀ p, 0 ≤ p → p ≤ 1 → costInfoRatio (twoArm 1) Δ c g ≤ costInfoRatio (twoArm p) Δ c g := by
  have h1 : costInfoRatio (twoArm 1) Δ c g = 0 := by
    rw [cids_two_arm_closed_form]
    simp [hΔ0]
  refine ⟨h1, fun p hp0 hp1 => ?_⟩
  rw [h1]
  exact costInfoRatio_nonneg _ Δ c g (twoArm_nonneg p hp0 hp1) (twoArm_sum p) hc hg

end InfoRL.CostIds
