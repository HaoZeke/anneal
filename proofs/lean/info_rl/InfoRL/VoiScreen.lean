import Mathlib

/-!
# Bayes-optimal value-of-information quench screening

Expected value of completing a quench, `evqc w z μ s τ = ∑ i, w i * max 0 (τ - (μ + s z i))`,
over a symmetric zero-mean discrete posterior (`w` nonnegative weights summing to one,
nodes `z` paired by an involution `σ` with `z (σ i) = -z i` and `w (σ i) = w i`). This covers
Gauss–Hermite and Student-t quadrature as well as exact symmetric empirical expectations.
-/

namespace InfoRL.VoiScreen

open Finset

variable {ι : Type*} [Fintype ι]

/-- Expected value of completing the quench (improvement below threshold `τ`). -/
noncomputable def evqc (w z : ι → ℝ) (μ s τ : ℝ) : ℝ :=
  ∑ i, w i * max 0 (τ - (μ + s * z i))

/-- **Theorem 4a (option-value floor, Jensen).** -/
theorem evqc_ge_intrinsic (w z : ι → ℝ) (μ s τ : ℝ) (hw : ∀ i, 0 ≤ w i)
    (hw1 : ∑ i, w i = 1) (hmean : ∑ i, w i * z i = 0) :
    evqc w z μ s τ ≥ max 0 (τ - μ) := by
  unfold evqc
  apply max_le
  · exact Finset.sum_nonneg fun i _ => mul_nonneg (hw i) (le_max_left _ _)
  · calc τ - μ = ∑ i, w i * (τ - (μ + s * z i)) := by
          simp only [mul_sub, mul_add, Finset.sum_sub_distrib, Finset.sum_add_distrib,
            ← Finset.sum_mul, hw1, one_mul]
          have : ∑ i, w i * (s * z i) = s * ∑ i, w i * z i := by
            rw [Finset.mul_sum]
            exact Finset.sum_congr rfl fun i _ => by ring
          rw [this, hmean]
          ring
      _ ≤ ∑ i, w i * max 0 (τ - (μ + s * z i)) :=
          Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (le_max_right _ _) (hw i)

/-- The symmetrized payoff `u ↦ max 0 (k - u) + max 0 (k + u)` is even. -/
private lemma pair_even (k u : ℝ) :
    max 0 (k - -u) + max 0 (k + -u) = max 0 (k - u) + max 0 (k + u) := by
  rw [sub_neg_eq_add, ← sub_eq_add_neg, add_comm]

/-- The symmetrized payoff is monotone on `[0, ∞)` (convex and even). -/
private lemma pair_mono (k u₁ u₂ : ℝ) (h0 : 0 ≤ u₁) (h : u₁ ≤ u₂) :
    max 0 (k - u₁) + max 0 (k + u₁) ≤ max 0 (k - u₂) + max 0 (k + u₂) := by
  rcases le_total 0 (k - u₁) with h1 | h1 <;> rcases le_total 0 (k + u₁) with h2 | h2 <;>
    rcases le_total 0 (k - u₂) with h3 | h3 <;> rcases le_total 0 (k + u₂) with h4 | h4 <;>
    simp only [max_eq_left, max_eq_right, h1, h2, h3, h4] <;> linarith

private lemma pair_mono_abs (k u₁ u₂ : ℝ) (h : |u₁| ≤ |u₂|) :
    max 0 (k - u₁) + max 0 (k + u₁) ≤ max 0 (k - u₂) + max 0 (k + u₂) := by
  have key : ∀ u, max 0 (k - u) + max 0 (k + u) = max 0 (k - |u|) + max 0 (k + |u|) := by
    intro u
    rcases abs_choice u with hu | hu <;> rw [hu]
    exact (pair_even k u).symm
  rw [key u₁, key u₂]
  exact pair_mono k _ _ (abs_nonneg _) h

/-- Pairing identity: `2 · evqc` is the sum of symmetrized payoffs over the nodes. -/
private lemma two_evqc_eq (w z : ι → ℝ) (σ : ι → ι) (hσ : Function.Involutive σ)
    (hz : ∀ i, z (σ i) = -z i) (hw : ∀ i, w (σ i) = w i) (μ s τ : ℝ) :
    2 * evqc w z μ s τ =
      ∑ i, w i * (max 0 ((τ - μ) - s * z i) + max 0 ((τ - μ) + s * z i)) := by
  have hrefl : evqc w z μ s τ = ∑ i, w i * max 0 ((τ - μ) + s * z i) := by
    unfold evqc
    rw [← Equiv.sum_comp hσ.toPerm]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [Function.Involutive.coe_toPerm, hz, hw]
    congr 2
    ring
  have hdir : evqc w z μ s τ = ∑ i, w i * max 0 ((τ - μ) - s * z i) := by
    unfold evqc
    refine Finset.sum_congr rfl fun i _ => ?_
    congr 2
    ring
  rw [two_mul]
  nth_rewrite 1 [hdir]
  rw [hrefl, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun i _ => (mul_add _ _ _).symm

/-- **Theorem 4b (option value grows with epistemic uncertainty).** For a symmetric
posterior, `evqc` is monotone in the predictive scale `s ≥ 0`. -/
theorem evqc_mono_scale (w z : ι → ℝ) (σ : ι → ι) (hσ : Function.Involutive σ)
    (hz : ∀ i, z (σ i) = -z i) (hwσ : ∀ i, w (σ i) = w i) (hw : ∀ i, 0 ≤ w i)
    (μ τ s₁ s₂ : ℝ) (hs₁ : 0 ≤ s₁) (hs : s₁ ≤ s₂) :
    evqc w z μ s₁ τ ≤ evqc w z μ s₂ τ := by
  have h : 2 * evqc w z μ s₁ τ ≤ 2 * evqc w z μ s₂ τ := by
    rw [two_evqc_eq w z σ hσ hz hwσ, two_evqc_eq w z σ hσ hz hwσ]
    refine Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ?_ (hw i)
    apply pair_mono_abs
    rw [abs_mul, abs_mul, abs_of_nonneg hs₁, abs_of_nonneg (hs₁.trans hs)]
    exact mul_le_mul_of_nonneg_right hs (abs_nonneg _)
  linarith

/-- **Theorem 4c (antitone in predicted mean).** -/
theorem evqc_antitone_mean (w z : ι → ℝ) (s τ : ℝ) (hw : ∀ i, 0 ≤ w i) :
    Antitone (fun μ => evqc w z μ s τ) := by
  intro μ₁ μ₂ h
  unfold evqc
  refine Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ?_ (hw i)
  exact max_le_max le_rfl (by linarith)

/-- **Theorem 4c (monotone in threshold).** -/
theorem evqc_mono_threshold (w z : ι → ℝ) (μ s : ℝ) (hw : ∀ i, 0 ≤ w i) :
    Monotone (fun τ => evqc w z μ s τ) := by
  intro τ₁ τ₂ h
  unfold evqc
  refine Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ?_ (hw i)
  exact max_le_max le_rfl (by linarith)

/-- **Theorem 4d (cost-screen reduction).** With improvement probability `p`, gain `R > 0`,
and completion cost `Q = R - S > 0`, completing the quench has positive expected net value
iff `p` exceeds the break-even probability `Q / (Q + R)`. -/
theorem evqc_cost_screen_reduction (p R S Q : ℝ) (_hp0 : 0 ≤ p) (_hp1 : p ≤ 1) (hR : 0 < R)
    (_hQdef : Q = R - S) (hQ : 0 < Q) :
    p * R - (1 - p) * Q > 0 ↔ p > Q / (Q + R) := by
  rw [gt_iff_lt, gt_iff_lt, div_lt_iff₀ (by linarith)]
  constructor <;> intro h <;> linarith

end InfoRL.VoiScreen
