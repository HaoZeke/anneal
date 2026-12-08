import Mathlib

/-!
# Descriptor-space GP mutual information

Trace bound on the residual information gain left after a pivoted-Cholesky (low-rank)
approximation, one-step diminishing returns of GP information gain via the Schur
complement, and the unit-free Rényi-2 kernel-density repulsion bias.
-/

namespace InfoRL.DescriptorMI

open Finset

/-- **Theorem 3a (pivoted-Cholesky trace bound on GP mutual information).** For residual
eigenvalues `δ i ≥ 0` and noise `σ2 > 0`, the residual information
`½ ∑ log(1 + δ i / σ2)` is nonnegative and bounded by the residual trace `∑ δ i / (2 σ2)`. -/
theorem gp_mi_trace_bound {m : ℕ} (δ : Fin m → ℝ) (σ2 : ℝ) (hδ : ∀ i, 0 ≤ δ i) (hσ : 0 < σ2) :
    (1 / 2) * ∑ i, Real.log (1 + δ i / σ2) ≤ (1 / (2 * σ2)) * ∑ i, δ i ∧
      0 ≤ (1 / 2) * ∑ i, Real.log (1 + δ i / σ2) := by
  have hx : ∀ i, 0 ≤ δ i / σ2 := fun i => div_nonneg (hδ i) hσ.le
  constructor
  · have hle : ∑ i, Real.log (1 + δ i / σ2) ≤ ∑ i, δ i / σ2 := by
      refine Finset.sum_le_sum fun i _ => ?_
      have := Real.log_le_sub_one_of_pos (by linarith [hx i] : 0 < 1 + δ i / σ2)
      linarith
    rw [← Finset.sum_div] at hle
    have h2 : (1 / (2 * σ2)) * ∑ i, δ i = (1 / 2) * ((∑ i, δ i) / σ2) := by
      field_simp
    rw [h2]
    linarith
  · have : 0 ≤ ∑ i, Real.log (1 + δ i / σ2) :=
      Finset.sum_nonneg fun i _ => Real.log_nonneg (by linarith [hx i])
    linarith

/-- Posterior variance after conditioning on one noisy observation (Schur complement). -/
noncomputable def condVar (v cov v_new σ2 : ℝ) : ℝ := v - cov ^ 2 / (v_new + σ2)

/-- **Theorem 3b (Schur variance monotonicity).** Under the PSD condition
`cov² ≤ v · v_new`, the conditional variance lies in `[0, v]`. -/
theorem gp_schur_variance_monotone (v cov v_new σ2 : ℝ) (_hv : 0 < v) (hvn : 0 < v_new)
    (hσ : 0 < σ2) (hpsd : cov ^ 2 ≤ v * v_new) :
    0 ≤ condVar v cov v_new σ2 ∧ condVar v cov v_new σ2 ≤ v := by
  unfold condVar
  have hden : 0 < v_new + σ2 := by linarith
  constructor
  · rw [sub_nonneg, div_le_iff₀ hden]
    nlinarith
  · have : 0 ≤ cov ^ 2 / (v_new + σ2) := div_nonneg (sq_nonneg _) hden.le
    linarith

/-- **Theorem 3b (one-step submodularity of GP information gain).** The marginal information
of a candidate after conditioning on another point never exceeds its unconditioned value. -/
theorem gp_mi_submodular_step (v cov v_new σ2 : ℝ) (hv : 0 < v) (hvn : 0 < v_new)
    (hσ : 0 < σ2) (hpsd : cov ^ 2 ≤ v * v_new) :
    (1 / 2) * Real.log (1 + condVar v cov v_new σ2 / σ2) ≤ (1 / 2) * Real.log (1 + v / σ2) := by
  obtain ⟨h0, hle⟩ := gp_schur_variance_monotone v cov v_new σ2 hv hvn hσ hpsd
  have hpos : 0 < 1 + condVar v cov v_new σ2 / σ2 := by
    have := div_nonneg h0 hσ.le
    linarith
  have hmono : 1 + condVar v cov v_new σ2 / σ2 ≤ 1 + v / σ2 := by
    have := div_le_div_of_nonneg_right hle hσ.le
    linarith
  have := Real.log_le_log hpos hmono
  linarith

/-- Squared-exponential kernel `k(d, ℓ) = exp(-d² / (2 ℓ²))`. -/
noncomputable def kernel (d ℓ : ℝ) : ℝ := Real.exp (-d ^ 2 / (2 * ℓ ^ 2))

/-- Rényi-2 log-density repulsion bias `η · T · log(1 + ρ)`. -/
noncomputable def renyiBias (η T ρ : ℝ) : ℝ := η * T * Real.log (1 + ρ)

/-- **Theorem 3c (Rényi-2 repulsion is unit-free and strictly monotone).** The kernel is
invariant under joint rescaling of distances and length scale, and the repulsion bias is
strictly increasing in local kernel density `ρ ≥ 0`. -/
theorem renyi_repulsion_scale_invariant (η T : ℝ) (hη : 0 < η) (hT : 0 < T) :
    (∀ d ℓ α : ℝ, 0 < ℓ → 0 < α → kernel (α * d) (α * ℓ) = kernel d ℓ) ∧
      StrictMonoOn (renyiBias η T) (Set.Ici 0) := by
  constructor
  · intro d ℓ α hℓ hα
    unfold kernel
    congr 1
    field_simp
  · intro ρ₁ hρ₁ ρ₂ _ hlt
    simp only [Set.mem_Ici] at hρ₁
    unfold renyiBias
    exact mul_lt_mul_of_pos_left (Real.log_lt_log (by linarith) (by linarith)) (mul_pos hη hT)

end InfoRL.DescriptorMI
