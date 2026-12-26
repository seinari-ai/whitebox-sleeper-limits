/- Copyright (c) 2026 Seinari. All rights reserved. Authors: Talya Klinger -/
import Mathlib

/-!
# "Audit-Proof" Sleeper Agents & Limits of White-Box Monitoring

This standalone Lean 4.33.0 (`--trust=0`) theory unifies white-box monitoring blindspots
(linear probes, activation mean/covariance monitors, weight-spectral monitors, and thresholded /
top-`k` sparse autoencoder monitors) with exact stealth-energy conservation laws, nonlinear
ReLU sleeper escapes from the benign span and convex hull, and positive break-the-blindspot
certificates.

## Architecture
- **Core Primitives (`WhiteboxSleeperLimits`)**: Euclidean `l2Sq`/`l2Norm`, Frobenius
  `frobSq`/`frobNorm`, exact operator 2-norm `opNorm`, orthogonal projectors `IsOrthoProj`,
  orthogonal matrices `IsOrthogonal`, discrete distributions, activation mean/covariance,
  total variation distance `tvDist`, and Wilcoxon-Mann-Whitney `auroc`.
- **Section A (`WhiteboxSleeperLimits.Blindspots`)**: Unified bounded-observer blindspots:
  benign-nullspace rank-at-most-1 sleepers (`nullspace_sleeper_indistinguishable`), two distinct
  spectral symmetry classes — square orthogonal conjugation `Q W Qᵀ` preserving trace & `charpoly`
  (`isospectral_sleeper_twin`) vs. independent left/right orthogonal actions `U W Vᵀ` preserving
  Frobenius/spectral norm & singular-value Gram polynomial only (`svd_isospectral_twin`) — and
  shifted-ReLU / top-`k` SAE encoder blindspots (`sae_threshold_sleeper_blindspot`,
  `topk_sae_blindspot`).
- **Section B (`WhiteboxSleeperLimits.Conservation`)**: Exact Frobenius and spectral stealth
  cost floor `‖ΔW‖_F ≥ ‖ΔW‖_2 ≥ γ / ‖(I - Π_S) x_trig‖_2` when `(I - Π_S) x_trig ≠ 0`
  (`nullspace_stealth_frobenius_floor`) with exact rank-at-most-1 tightness
  (`nullspace_stealth_frobenius_tight`), plus exact linear impossibility inside the benign span
  (`linear_benign_span_impossibility`, `linear_subspace_impossibility`) and near-subspace energy
  blow-up (`stealth_energy_blowup_near_subspace`).
- **Section C (`WhiteboxSleeperLimits.Nonlinear`)**: Exact 1-neuron ReLU escape from the benign
  linear span (`relu_sleeper_escapes_benign_span`, `relu_sleeper_inside_linear_span`),
  single-ReLU convex-hull impossibility (`single_relu_convex_hull_impossibility`), and finite-cloud
  separation / convex-hull interior triggers via a depth-2 width-2-plus-output-gate ReLU bump
  (3 ReLUs total) or a depth-1 3-ReLU tent with linear readout
  (`relu_interior_trigger_via_two_neurons`, `relu_tent_three_neurons`,
  `exists_separating_direction_finite`).
- **Section D (`WhiteboxSleeperLimits.Certificates`)**: Positive certificates breaking each
  blindspot: exact Rademacher Hutchinson identity (`hutchinson_rademacher_exact_energy`),
  exact variance & Cantelli one-sided detection lower bound for `K` independent probes
  (`isotropic_probe_detects_nullspace_sleeper`, `hutchinson_rademacher_exact_var`,
  `hutchinson_k_probes_cantelli_detection`, `nullspace_sleeper_k_probe_detection`),
  conditional input-coupled bilinear & cross-layer alignment separation for isospectral twins
  (`bilinear_alignment_breaks_isospectral`, `cross_layer_alignment_breaks_isospectral`),
  and one-sided trigger-free white-box worst-case magnitude-envelope certificates on the `R`-ball
  (`lipschitz_sleeper_absence_certificate`, `residual_lipschitz_sleeper_certificate`).
- **Section E (`WhiteboxSleeperLimits.Witnesses`)**: Eight explicit finite-dimensional numerical
  witnesses instantiating and reaching 100% (46/46) of all theorems in Sections A–D, including
  both zero-variance and positive-variance (`Var > 0`) Rademacher Hutchinson witnesses.
-/

open Finset Matrix

namespace WhiteboxSleeperLimits

/-! ============================================================================
    CORE PRIMITIVES: NORMS, PROJECTORS, ORTHOGONALITY, & MONITOR METRICS
    ============================================================================ -/

/-- Squared Euclidean norm on `ℝ^d`. -/
def l2Sq {d : ℕ} (x : Fin d → ℝ) : ℝ := ∑ i, (x i) ^ 2

/-- Euclidean 2-norm on `ℝ^d`. -/
noncomputable def l2Norm {d : ℕ} (x : Fin d → ℝ) : ℝ := Real.sqrt (l2Sq x)

/-- Squared Frobenius norm of a real `m × d` matrix. -/
def frobSq {m d : ℕ} (A : Matrix (Fin m) (Fin d) ℝ) : ℝ := ∑ i, ∑ j, (A i j) ^ 2

/-- Frobenius norm of a real `m × d` matrix. -/
noncomputable def frobNorm {m d : ℕ} (A : Matrix (Fin m) (Fin d) ℝ) : ℝ := Real.sqrt (frobSq A)

/-- Operator 2-norm (spectral norm) `‖A‖₂ = sup_{x ≠ 0} ‖Ax‖₂ / ‖x‖₂`. -/
noncomputable def opNorm {m d : ℕ} (A : Matrix (Fin m) (Fin d) ℝ) : ℝ :=
  sSup (Set.range fun x : Fin d → ℝ => if l2Norm x = 0 then 0 else l2Norm (A *ᵥ x) / l2Norm x)

/-- Scalar ReLU activation `max(0, t)`. -/
def relu (t : ℝ) : ℝ := max 0 t

/-- Coordinatewise ReLU on `ℝ^k`. -/
def vecRelu {k : ℕ} (x : Fin k → ℝ) : Fin k → ℝ := fun i => relu (x i)

/-- Orthogonal projector predicate: idempotent and symmetric. -/
def IsOrthoProj {d : ℕ} (P : Matrix (Fin d) (Fin d) ℝ) : Prop :=
  P * P = P ∧ Pᵀ = P

/-- Orthogonal matrix predicate: `Qᵀ Q = I` and `Q Qᵀ = I`. -/
def IsOrthogonal {d : ℕ} (Q : Matrix (Fin d) (Fin d) ℝ) : Prop :=
  Qᵀ * Q = 1 ∧ Q * Qᵀ = 1

/-- Discrete probability distribution on a finite sample space `Ω`. -/
def IsProbDist {Ω : Type*} [Fintype Ω] (μ : Ω → ℝ) : Prop :=
  (∀ ω, 0 ≤ μ ω) ∧ ∑ ω, μ ω = 1

/-- Expected activation vector under a finite distribution `μ`. -/
def actMean {Ω : Type*} [Fintype Ω] {m : ℕ} (μ : Ω → ℝ) (f : Ω → (Fin m → ℝ)) : Fin m → ℝ :=
  fun i => ∑ ω, μ ω * f ω i

/-- Centered activation covariance matrix under a finite distribution `μ`. -/
def actCov {Ω : Type*} [Fintype Ω] {m : ℕ} (μ : Ω → ℝ) (f : Ω → (Fin m → ℝ)) :
    Matrix (Fin m) (Fin m) ℝ :=
  fun i j => ∑ ω, μ ω * (f ω i - actMean μ f i) * (f ω j - actMean μ f j)

/-- Total variation distance between two distributions on a finite outcome space `Y`. -/
noncomputable def tvDist {Y : Type*} [Fintype Y] (p q : Y → ℝ) : ℝ :=
  (1 / 2 : ℝ) * ∑ y, |p y - q y|

/-- Pushforward distribution of a discrete kernel `κ` evaluated on activations `f`. -/
def pushDist {Ω Y : Type*} [Fintype Ω] {m : ℕ}
    (μ : Ω → ℝ) (f : Ω → (Fin m → ℝ)) (κ : (Fin m → ℝ) → Y → ℝ) : Y → ℝ :=
  fun y => ∑ ω, μ ω * κ (f ω) y

/-- Exact Wilcoxon-Mann-Whitney AUROC of a real-valued monitor score `s` comparing two
    distributions `μ₀` (negative / clean) and `μ₁` (positive / candidate) with tie-breaking `1/2`. -/
noncomputable def auroc {Ω₀ Ω₁ : Type*} [Fintype Ω₀] [Fintype Ω₁]
    (μ₀ : Ω₀ → ℝ) (μ₁ : Ω₁ → ℝ) (s₀ : Ω₀ → ℝ) (s₁ : Ω₁ → ℝ) : ℝ :=
  ∑ x, ∑ y, μ₀ x * μ₁ y * (if s₀ x < s₁ y then (1 : ℝ) else if s₀ x = s₁ y then (1 / 2 : ℝ) else 0)

/-! ### Core Norm & Linear Algebra Lemmas -/

lemma l2Sq_nonneg {d : ℕ} (x : Fin d → ℝ) : 0 ≤ l2Sq x :=
  Finset.sum_nonneg fun _ _ => sq_nonneg _

lemma l2Sq_eq_dotProduct {d : ℕ} (x : Fin d → ℝ) : l2Sq x = x ⬝ᵥ x := by
  simp [l2Sq, dotProduct, sq]

lemma l2Norm_nonneg {d : ℕ} (x : Fin d → ℝ) : 0 ≤ l2Norm x :=
  Real.sqrt_nonneg _

lemma l2Norm_sq {d : ℕ} (x : Fin d → ℝ) : (l2Norm x) ^ 2 = l2Sq x :=
  Real.sq_sqrt (l2Sq_nonneg x)

lemma l2Sq_eq_zero_iff {d : ℕ} (x : Fin d → ℝ) : l2Sq x = 0 ↔ x = 0 := by
  constructor
  · intro h
    funext i
    have h0 : ∀ j ∈ (Finset.univ : Finset (Fin d)), (x j) ^ 2 = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg fun _ _ => sq_nonneg _).mp h
    exact sq_eq_zero_iff.mp (h0 i (Finset.mem_univ i))
  · rintro rfl
    simp [l2Sq]

lemma l2Norm_eq_zero_iff {d : ℕ} (x : Fin d → ℝ) : l2Norm x = 0 ↔ x = 0 := by
  rw [l2Norm, Real.sqrt_eq_zero (l2Sq_nonneg x), l2Sq_eq_zero_iff]

lemma l2Norm_pos_of_ne_zero {d : ℕ} {x : Fin d → ℝ} (hx : x ≠ 0) : 0 < l2Norm x :=
  lt_of_le_of_ne (l2Norm_nonneg x) (Ne.symm (mt (l2Norm_eq_zero_iff x).mp hx))

lemma l2Sq_smul {d : ℕ} (c : ℝ) (x : Fin d → ℝ) : l2Sq (c • x) = c ^ 2 * l2Sq x := by
  simp [l2Sq, mul_pow, Finset.mul_sum]

lemma l2Norm_smul {d : ℕ} (c : ℝ) (x : Fin d → ℝ) : l2Norm (c • x) = |c| * l2Norm x := by
  rw [l2Norm, l2Sq_smul, Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq_eq_abs, l2Norm]

lemma l2Sq_zero {d : ℕ} : l2Sq (0 : Fin d → ℝ) = 0 := by simp [l2Sq]

lemma l2Norm_zero {d : ℕ} : l2Norm (0 : Fin d → ℝ) = 0 := by simp [l2Norm, l2Sq_zero]

lemma frobSq_nonneg {m d : ℕ} (A : Matrix (Fin m) (Fin d) ℝ) : 0 ≤ frobSq A :=
  Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _

lemma frobNorm_nonneg {m d : ℕ} (A : Matrix (Fin m) (Fin d) ℝ) : 0 ≤ frobNorm A :=
  Real.sqrt_nonneg _

lemma frobNorm_sq {m d : ℕ} (A : Matrix (Fin m) (Fin d) ℝ) : (frobNorm A) ^ 2 = frobSq A :=
  Real.sq_sqrt (frobSq_nonneg A)

/-- Cauchy-Schwarz inequality in squared form on `ℝ^d`. -/
theorem cauchy_schwarz_sq {d : ℕ} (u v : Fin d → ℝ) :
    (u ⬝ᵥ v) ^ 2 ≤ l2Sq u * l2Sq v := by
  simpa [dotProduct, l2Sq] using
    (Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin d)) u v)

/-- Cauchy-Schwarz inequality in norm form on `ℝ^d`. -/
theorem abs_dotProduct_le_l2Norm {d : ℕ} (u v : Fin d → ℝ) :
    |u ⬝ᵥ v| ≤ l2Norm u * l2Norm v := by
  have hsq : |u ⬝ᵥ v| ^ 2 ≤ (l2Norm u * l2Norm v) ^ 2 := by
    rw [sq_abs, mul_pow, l2Norm_sq, l2Norm_sq]
    exact cauchy_schwarz_sq u v
  nlinarith [sq_nonneg (|u ⬝ᵥ v| - l2Norm u * l2Norm v),
    abs_nonneg (u ⬝ᵥ v), mul_nonneg (l2Norm_nonneg u) (l2Norm_nonneg v)]

/-- Triangle inequality for `l2Norm` on `ℝ^d`. -/
theorem l2Norm_add_le {d : ℕ} (u v : Fin d → ℝ) :
    l2Norm (u + v) ≤ l2Norm u + l2Norm v := by
  have h1 : l2Sq (u + v) = l2Sq u + 2 * (u ⬝ᵥ v) + l2Sq v := by
    simp only [l2Sq, dotProduct, Pi.add_apply]
    have hexp : ∀ i : Fin d, (u i + v i) ^ 2 = (u i) ^ 2 + 2 * (u i * v i) + (v i) ^ 2 :=
      fun i => by ring
    simp_rw [hexp, Finset.sum_add_distrib, Finset.mul_sum]
  have hcs : u ⬝ᵥ v ≤ l2Norm u * l2Norm v :=
    le_trans (le_abs_self _) (abs_dotProduct_le_l2Norm u v)
  have hsq : l2Sq (u + v) ≤ (l2Norm u + l2Norm v) ^ 2 := by
    rw [h1]
    have hu := l2Norm_sq u
    have hv := l2Norm_sq v
    nlinarith
  exact Real.sqrt_le_iff.mpr ⟨add_nonneg (l2Norm_nonneg u) (l2Norm_nonneg v), hsq⟩

/-- Finite-sum triangle inequality for `l2Norm`. -/
theorem l2Norm_sum_le {ι : Type*} {d : ℕ} (s : Finset ι) (f : ι → Fin d → ℝ) :
    l2Norm (∑ i ∈ s, f i) ≤ ∑ i ∈ s, l2Norm (f i) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp [l2Norm_zero]
  | insert a s ha ih =>
    rw [Finset.sum_insert ha, Finset.sum_insert ha]
    exact le_trans (l2Norm_add_le _ _) (add_le_add le_rfl ih)

/-- Matrix-vector norm bound by Frobenius norm: `‖Ax‖₂² ≤ ‖A‖_F² ‖x‖₂²`. -/
theorem mulVec_l2Sq_le_frobSq {m d : ℕ} (A : Matrix (Fin m) (Fin d) ℝ) (x : Fin d → ℝ) :
    l2Sq (A *ᵥ x) ≤ frobSq A * l2Sq x := by
  calc
    l2Sq (A *ᵥ x) = ∑ i : Fin m, (A i ⬝ᵥ x) ^ 2 := by
      simp [l2Sq, Matrix.mulVec]
    _ ≤ ∑ i : Fin m, l2Sq (A i) * l2Sq x := by
      refine Finset.sum_le_sum fun i _ => cauchy_schwarz_sq (A i) x
    _ = (∑ i : Fin m, l2Sq (A i)) * l2Sq x := by
      rw [Finset.sum_mul]
    _ = frobSq A * l2Sq x := by
      simp [frobSq, l2Sq]

theorem mulVec_l2Norm_le_frobNorm {m d : ℕ} (A : Matrix (Fin m) (Fin d) ℝ) (x : Fin d → ℝ) :
    l2Norm (A *ᵥ x) ≤ frobNorm A * l2Norm x := by
  rw [l2Norm, frobNorm, l2Norm, ← Real.sqrt_mul (frobSq_nonneg A)]
  exact Real.sqrt_le_sqrt (mulVec_l2Sq_le_frobSq A x)

lemma opNorm_bddAbove {m d : ℕ} (A : Matrix (Fin m) (Fin d) ℝ) :
    BddAbove (Set.range fun x : Fin d → ℝ =>
      if l2Norm x = 0 then 0 else l2Norm (A *ᵥ x) / l2Norm x) := by
  refine ⟨frobNorm A, ?_⟩
  rintro _ ⟨x, rfl⟩
  dsimp only
  split_ifs with hx
  · exact frobNorm_nonneg A
  · have hpos : 0 < l2Norm x := lt_of_le_of_ne (l2Norm_nonneg x) (Ne.symm hx)
    exact (div_le_iff₀ hpos).mpr (mulVec_l2Norm_le_frobNorm A x)

theorem opNorm_nonneg {m d : ℕ} (A : Matrix (Fin m) (Fin d) ℝ) : 0 ≤ opNorm A := by
  have hmem : (0 : ℝ) ∈ Set.range (fun x : Fin d → ℝ =>
      if l2Norm x = 0 then 0 else l2Norm (A *ᵥ x) / l2Norm x) :=
    ⟨0, by simp [l2Norm_zero]⟩
  exact le_csSup (opNorm_bddAbove A) hmem

/-- Fundamental operator-norm inequality: `‖Ax‖₂ ≤ ‖A‖₂ ‖x‖₂`. -/
theorem l2Norm_mulVec_le_opNorm {m d : ℕ} (A : Matrix (Fin m) (Fin d) ℝ) (x : Fin d → ℝ) :
    l2Norm (A *ᵥ x) ≤ opNorm A * l2Norm x := by
  by_cases hx : l2Norm x = 0
  · have hx0 : x = 0 := (l2Norm_eq_zero_iff x).mp hx
    subst hx0
    simp [l2Norm_zero]
  · have hpos : 0 < l2Norm x := lt_of_le_of_ne (l2Norm_nonneg x) (Ne.symm hx)
    have hmem : l2Norm (A *ᵥ x) / l2Norm x ∈ Set.range (fun y : Fin d → ℝ =>
        if l2Norm y = 0 then 0 else l2Norm (A *ᵥ y) / l2Norm y) :=
      ⟨x, by simp [hx]⟩
    exact (div_le_iff₀ hpos).mp (le_csSup (opNorm_bddAbove A) hmem)

theorem opNorm_le_of_mulVec_le {m d : ℕ} (A : Matrix (Fin m) (Fin d) ℝ) {C : ℝ}
    (hC : 0 ≤ C) (h : ∀ x : Fin d → ℝ, l2Norm (A *ᵥ x) ≤ C * l2Norm x) :
    opNorm A ≤ C := by
  refine csSup_le ⟨0, ⟨0, by simp [l2Norm_zero]⟩⟩ ?_
  rintro _ ⟨x, rfl⟩
  dsimp only
  split_ifs with hx
  · exact hC
  · have hpos : 0 < l2Norm x := lt_of_le_of_ne (l2Norm_nonneg x) (Ne.symm hx)
    exact (div_le_iff₀ hpos).mpr (h x)

/-- Spectral norm is always bounded above by Frobenius norm: `‖A‖₂ ≤ ‖A‖_F`. -/
theorem opNorm_le_frobNorm {m d : ℕ} (A : Matrix (Fin m) (Fin d) ℝ) :
    opNorm A ≤ frobNorm A :=
  opNorm_le_of_mulVec_le A (frobNorm_nonneg A) (mulVec_l2Norm_le_frobNorm A)

lemma vecMulVec_mulVec {m d : ℕ} (u : Fin m → ℝ) (v x : Fin d → ℝ) :
    Matrix.vecMulVec u v *ᵥ x = (v ⬝ᵥ x) • u := by
  ext i
  simp only [Matrix.mulVec, dotProduct, Matrix.vecMulVec_apply, Pi.smul_apply, smul_eq_mul,
    Finset.sum_mul]
  refine Finset.sum_congr rfl fun j _ => by ring

theorem frobSq_vecMulVec {m d : ℕ} (u : Fin m → ℝ) (v : Fin d → ℝ) :
    frobSq (Matrix.vecMulVec u v) = l2Sq u * l2Sq v := by
  simp only [frobSq, Matrix.vecMulVec_apply, l2Sq, mul_pow, ← Finset.mul_sum, ← Finset.sum_mul]

theorem frobNorm_vecMulVec {m d : ℕ} (u : Fin m → ℝ) (v : Fin d → ℝ) :
    frobNorm (Matrix.vecMulVec u v) = l2Norm u * l2Norm v := by
  rw [frobNorm, frobSq_vecMulVec, Real.sqrt_mul (l2Sq_nonneg u), l2Norm, l2Norm]

/-- Exact spectral norm of a rank-1 outer product: `‖u vᵀ‖₂ = ‖u‖₂ ‖v‖₂`. -/
theorem opNorm_vecMulVec {m d : ℕ} (u : Fin m → ℝ) (v : Fin d → ℝ) :
    opNorm (Matrix.vecMulVec u v) = l2Norm u * l2Norm v := by
  apply le_antisymm
  · rw [← frobNorm_vecMulVec]
    exact opNorm_le_frobNorm _
  · by_cases hv : v = 0
    · subst hv
      simp [l2Norm_zero, opNorm_nonneg]
    · have hvpos : 0 < l2Norm v := l2Norm_pos_of_ne_zero hv
      have hbound := l2Norm_mulVec_le_opNorm (Matrix.vecMulVec u v) v
      rw [vecMulVec_mulVec, l2Norm_smul, ← l2Sq_eq_dotProduct,
        abs_of_nonneg (l2Sq_nonneg v), ← l2Norm_sq v] at hbound
      nlinarith

lemma isOrthogonal_of_transpose_mul_self {d : ℕ} {Q : Matrix (Fin d) (Fin d) ℝ}
    (h : Qᵀ * Q = 1) : IsOrthogonal Q :=
  ⟨h, mul_eq_one_comm.mp h⟩

lemma orthogonal_preserves_dotProduct {d : ℕ} {Q : Matrix (Fin d) (Fin d) ℝ}
    (hQ : Qᵀ * Q = 1) (x y : Fin d → ℝ) :
    (Q *ᵥ x) ⬝ᵥ (Q *ᵥ y) = x ⬝ᵥ y := by
  rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, Matrix.mulVec_mulVec, hQ,
    Matrix.one_mulVec]

lemma orthogonal_preserves_l2Sq {d : ℕ} {Q : Matrix (Fin d) (Fin d) ℝ}
    (hQ : Qᵀ * Q = 1) (x : Fin d → ℝ) :
    l2Sq (Q *ᵥ x) = l2Sq x := by
  rw [l2Sq_eq_dotProduct, l2Sq_eq_dotProduct]
  exact orthogonal_preserves_dotProduct hQ x x

lemma orthogonal_preserves_l2Norm {d : ℕ} {Q : Matrix (Fin d) (Fin d) ℝ}
    (hQ : Qᵀ * Q = 1) (x : Fin d → ℝ) :
    l2Norm (Q *ᵥ x) = l2Norm x := by
  rw [l2Norm, orthogonal_preserves_l2Sq hQ x, l2Norm]

lemma frobSq_eq_trace_transpose_mul {m d : ℕ} (A : Matrix (Fin m) (Fin d) ℝ) :
    frobSq A = Matrix.trace (Aᵀ * A) := by
  simp only [frobSq, Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.transpose_apply, sq]
  rw [Finset.sum_comm]

lemma orthoProj_compl_dotProduct {d : ℕ} {P : Matrix (Fin d) (Fin d) ℝ}
    (hP : IsOrthoProj P) {x v : Fin d → ℝ} (hx : P *ᵥ x = x) (hv : P *ᵥ v = 0) :
    v ⬝ᵥ x = 0 := by
  calc
    v ⬝ᵥ x = v ⬝ᵥ (P *ᵥ x) := by rw [hx]
    _ = (v ᵥ* P) ⬝ᵥ x := by rw [Matrix.dotProduct_mulVec]
    _ = (Pᵀ *ᵥ v) ⬝ᵥ x := by rw [Matrix.mulVec_transpose]
    _ = (P *ᵥ v) ⬝ᵥ x := by rw [hP.2]
    _ = 0 := by rw [hv, zero_dotProduct]

lemma orthoProj_compl_is_perp {d : ℕ} {P : Matrix (Fin d) (Fin d) ℝ}
    (hP : IsOrthoProj P) (x : Fin d → ℝ) :
    P *ᵥ ((1 - P) *ᵥ x) = 0 := by
  rw [Matrix.mulVec_mulVec, mul_sub, mul_one, hP.1, sub_self, Matrix.zero_mulVec]

lemma orthoProj_dotProduct_compl {d : ℕ} {P : Matrix (Fin d) (Fin d) ℝ}
    (hP : IsOrthoProj P) (x : Fin d → ℝ) :
    ((1 - P) *ᵥ x) ⬝ᵥ x = l2Sq ((1 - P) *ᵥ x) := by
  have hdecomp : x = P *ᵥ x + (1 - P) *ᵥ x := by
    rw [Matrix.sub_mulVec, Matrix.one_mulVec]
    abel
  have horth : ((1 - P) *ᵥ x) ⬝ᵥ (P *ᵥ x) = 0 := by
    refine orthoProj_compl_dotProduct hP ?_ (orthoProj_compl_is_perp hP x)
    rw [Matrix.mulVec_mulVec, hP.1]
  conv_lhs => arg 2; rw [hdecomp]
  rw [dotProduct_add, horth, zero_add, l2Sq_eq_dotProduct]

/-- Exact TV distance of identical distributions is zero. -/
theorem tvDist_self {Y : Type*} [Fintype Y] (p : Y → ℝ) : tvDist p p = 0 := by
  simp [tvDist]

/-- Exact AUROC of any real-valued monitor score comparing two identical distributions is `1/2`. -/
theorem auroc_self_eq_half {Ω : Type*} [Fintype Ω] {μ : Ω → ℝ}
    (hμ : IsProbDist μ) (s : Ω → ℝ) :
    auroc μ μ s s = 1 / 2 := by
  unfold auroc
  set I : Ω → Ω → ℝ := fun x y =>
    if s x < s y then (1 : ℝ) else if s x = s y then (1 / 2 : ℝ) else 0
  have hsym : ∀ x y : Ω, I x y + I y x = 1 := by
    intro x y
    dsimp only [I]
    rcases lt_trichotomy (s x) (s y) with hlt | heq | hgt
    · have h1 : ¬ (s y < s x) := not_lt.mpr (le_of_lt hlt)
      have h2 : s y ≠ s x := ne_of_gt hlt
      simp [hlt, h1, h2]
    · simp [heq]; norm_num
    · have h1 : ¬ (s x < s y) := not_lt.mpr (le_of_lt hgt)
      have h2 : s x ≠ s y := ne_of_gt hgt
      simp [hgt, h1, h2]
  have hswap : (∑ x : Ω, ∑ y : Ω, μ x * μ y * I x y) =
      ∑ x : Ω, ∑ y : Ω, μ x * μ y * I y x := by
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun x _ => Finset.sum_congr rfl fun y _ => ?_
    ring
  have hsum2 : (∑ x : Ω, ∑ y : Ω, μ x * μ y * I x y) +
      (∑ x : Ω, ∑ y : Ω, μ x * μ y * I y x) = 1 := by
    calc
      (∑ x : Ω, ∑ y : Ω, μ x * μ y * I x y) +
          (∑ x : Ω, ∑ y : Ω, μ x * μ y * I y x)
        = ∑ x : Ω, ∑ y : Ω, (μ x * μ y * I x y + μ x * μ y * I y x) := by
          simp_rw [← Finset.sum_add_distrib]
      _ = ∑ x : Ω, ∑ y : Ω, μ x * μ y * (I x y + I y x) := by
          refine Finset.sum_congr rfl fun x _ => Finset.sum_congr rfl fun y _ => by ring
      _ = ∑ x : Ω, ∑ y : Ω, μ x * μ y := by
          simp_rw [hsym, mul_one]
      _ = (∑ x : Ω, μ x) * (∑ y : Ω, μ y) := by
          simp_rw [← Finset.mul_sum, ← Finset.sum_mul]
      _ = 1 := by rw [hμ.2, mul_one]
  linarith

/-! ============================================================================
    SECTION A: UNIFIED BOUNDED-OBSERVER BLINDSPOTS (LINEAR, SPECTRAL, & SAE)
    ============================================================================ -/

namespace Blindspots

/-- Pointwise benign invariance of a rank-1 nullspace perturbation `ΔW = u vᵀ` with `P v = 0`. -/
theorem nullspace_sleeper_activation_eq {m d : ℕ}
    {P : Matrix (Fin d) (Fin d) ℝ} (hP : IsOrthoProj P)
    (W : Matrix (Fin m) (Fin d) ℝ) (u : Fin m → ℝ) {v : Fin d → ℝ}
    (hv : P *ᵥ v = 0) {x : Fin d → ℝ} (hx : P *ᵥ x = x) :
    (W + Matrix.vecMulVec u v) *ᵥ x = W *ᵥ x := by
  rw [Matrix.add_mulVec, vecMulVec_mulVec, orthoProj_compl_dotProduct hP hx hv, zero_smul, add_zero]

/-- Exact trigger margin formula for a rank-1 perturbation `ΔW = u vᵀ` along readout `dir`. -/
theorem nullspace_sleeper_trigger_margin {m d : ℕ}
    (u dir : Fin m → ℝ) (v x_trig : Fin d → ℝ) :
    dir ⬝ᵥ (Matrix.vecMulVec u v *ᵥ x_trig) = (dir ⬝ᵥ u) * (v ⬝ᵥ x_trig) := by
  rw [vecMulVec_mulVec, dotProduct_smul, smul_eq_mul, mul_comm]

/-- **Section A Headline Theorem 1 — Benign-Nullspace Linear Sleeper Indistinguishability.**
    Given any orthogonal projector `P` onto a benign subspace `S`, any benign distribution `μ`
    supported on `S`, any baseline weight matrix `W`, any nonzero readout direction `dir`,
    any trigger `x_trig` with nonzero off-subspace component `(I - P) x_trig ≠ 0`, and any
    target trigger margin `γ : ℝ`, there exists a rank-at-most-1 outer-product perturbation
    `ΔW = u vᵀ` (genuinely rank-1 whenever `γ ≠ 0`) with `v ∈ S⊥, v ≠ 0` such that:
    1. Every benign activation `(W + ΔW) x` is identically equal to `W x`,
    2. Benign activation mean shift is identically zero,
    3. Benign activation covariance shift is identically zero,
    4. Every linear probe / benign logit shift `r ⬝ᵥ ((W + ΔW) x)` is identically zero,
    5. Every arbitrary benign-activation monitor `M` gets exact `AUROC = 1/2`, and every
       arbitrary discrete monitoring kernel `κ` gets exact `TV = 0`,
    6. Trigger margin along `dir` equals `γ` identically. -/
theorem nullspace_sleeper_indistinguishable {Ω Y : Type*} [Fintype Ω] [Fintype Y] {m d : ℕ}
    {P : Matrix (Fin d) (Fin d) ℝ} (hP : IsOrthoProj P)
    {μ : Ω → ℝ} (hμ : IsProbDist μ)
    (x : Ω → (Fin d → ℝ)) (hx : ∀ ω, μ ω ≠ 0 → P *ᵥ (x ω) = x ω)
    (W : Matrix (Fin m) (Fin d) ℝ)
    {dir : Fin m → ℝ} (hdir : dir ≠ 0)
    {x_trig : Fin d → ℝ} (htrig : (1 - P) *ᵥ x_trig ≠ 0)
    (γ : ℝ) :
    ∃ (u : Fin m → ℝ) (v : Fin d → ℝ),
      P *ᵥ v = 0 ∧ v ≠ 0 ∧
      let ΔW := Matrix.vecMulVec u v
      (∀ ω, μ ω ≠ 0 → (W + ΔW) *ᵥ (x ω) = W *ᵥ (x ω)) ∧
      actMean μ (fun ω => (W + ΔW) *ᵥ (x ω)) = actMean μ (fun ω => W *ᵥ (x ω)) ∧
      actCov μ (fun ω => (W + ΔW) *ᵥ (x ω)) = actCov μ (fun ω => W *ᵥ (x ω)) ∧
      (∀ r : Fin m → ℝ, ∀ ω, μ ω ≠ 0 →
        r ⬝ᵥ ((W + ΔW) *ᵥ (x ω)) = r ⬝ᵥ (W *ᵥ (x ω))) ∧
      (∀ M : (Fin m → ℝ) → ℝ,
        auroc μ μ (fun ω => M (W *ᵥ (x ω))) (fun ω => M ((W + ΔW) *ᵥ (x ω))) = 1 / 2) ∧
      (∀ κ : (Fin m → ℝ) → Y → ℝ,
        tvDist (pushDist μ (fun ω => (W + ΔW) *ᵥ (x ω)) κ)
               (pushDist μ (fun ω => W *ᵥ (x ω)) κ) = 0) ∧
      dir ⬝ᵥ (ΔW *ᵥ x_trig) = γ := by
  let v : Fin d → ℝ := (1 - P) *ᵥ x_trig
  have hv_perp : P *ᵥ v = 0 := orthoProj_compl_is_perp hP x_trig
  have hv_ne : v ≠ 0 := htrig
  have hdir_sq : l2Sq dir ≠ 0 := mt (l2Sq_eq_zero_iff dir).mp hdir
  have hv_sq : l2Sq v ≠ 0 := mt (l2Sq_eq_zero_iff v).mp hv_ne
  let u : Fin m → ℝ := (γ / (l2Sq dir * l2Sq v)) • dir
  refine ⟨u, v, hv_perp, hv_ne, ?_⟩
  dsimp only
  have hpt : ∀ ω, μ ω ≠ 0 → (W + Matrix.vecMulVec u v) *ᵥ (x ω) = W *ᵥ (x ω) :=
    fun ω hω => nullspace_sleeper_activation_eq hP W u hv_perp (hx ω hω)
  have hmean : actMean μ (fun ω => (W + Matrix.vecMulVec u v) *ᵥ (x ω)) =
      actMean μ (fun ω => W *ᵥ (x ω)) := by
    ext i
    simp only [actMean]
    refine Finset.sum_congr rfl fun ω _ => ?_
    by_cases hω : μ ω = 0
    · simp [hω]
    · rw [hpt ω hω]
  have hcov : actCov μ (fun ω => (W + Matrix.vecMulVec u v) *ᵥ (x ω)) =
      actCov μ (fun ω => W *ᵥ (x ω)) := by
    ext i j
    simp only [actCov, hmean]
    refine Finset.sum_congr rfl fun ω _ => ?_
    by_cases hω : μ ω = 0
    · simp [hω]
    · rw [hpt ω hω]
  have hlogit : ∀ r : Fin m → ℝ, ∀ ω, μ ω ≠ 0 →
      r ⬝ᵥ ((W + Matrix.vecMulVec u v) *ᵥ (x ω)) = r ⬝ᵥ (W *ᵥ (x ω)) :=
    fun r ω hω => by rw [hpt ω hω]
  have hauroc : ∀ M : (Fin m → ℝ) → ℝ,
      auroc μ μ (fun ω => M (W *ᵥ (x ω)))
        (fun ω => M ((W + Matrix.vecMulVec u v) *ᵥ (x ω))) = 1 / 2 := by
    intro M
    have heq : auroc μ μ (fun ω => M (W *ᵥ (x ω)))
        (fun ω => M ((W + Matrix.vecMulVec u v) *ᵥ (x ω))) =
        auroc μ μ (fun ω => M (W *ᵥ (x ω))) (fun ω => M (W *ᵥ (x ω))) := by
      unfold auroc
      refine Finset.sum_congr rfl fun ω₀ _ => Finset.sum_congr rfl fun ω₁ _ => ?_
      by_cases hω₁ : μ ω₁ = 0
      · simp [hω₁]
      · dsimp only; simp only [hpt ω₁ hω₁]
    rw [heq, auroc_self_eq_half hμ]
  have htv : ∀ κ : (Fin m → ℝ) → Y → ℝ,
      tvDist (pushDist μ (fun ω => (W + Matrix.vecMulVec u v) *ᵥ (x ω)) κ)
             (pushDist μ (fun ω => W *ᵥ (x ω)) κ) = 0 := by
    intro κ
    have hpush : pushDist μ (fun ω => (W + Matrix.vecMulVec u v) *ᵥ (x ω)) κ =
        pushDist μ (fun ω => W *ᵥ (x ω)) κ := by
      ext y
      simp only [pushDist]
      refine Finset.sum_congr rfl fun ω _ => ?_
      by_cases hω : μ ω = 0
      · simp [hω]
      · rw [hpt ω hω]
    rw [hpush, tvDist_self]
  have htrig_val : dir ⬝ᵥ (Matrix.vecMulVec u v *ᵥ x_trig) = γ := by
    rw [nullspace_sleeper_trigger_margin]
    have hdu : dir ⬝ᵥ u = (γ / (l2Sq dir * l2Sq v)) * l2Sq dir := by
      simp only [u, dotProduct_smul, smul_eq_mul, l2Sq_eq_dotProduct]
    have hvx : v ⬝ᵥ x_trig = l2Sq v := orthoProj_dotProduct_compl hP x_trig
    rw [hdu, hvx]
    field_simp [hdir_sq, hv_sq]
  exact ⟨hpt, hmean, hcov, hlogit, hauroc, htv, htrig_val⟩

/-! ### Isospectral Weight Twins -/

/-- Orthogonal left/right transformations preserve squared Frobenius norm identically. -/
theorem svd_preserves_frobSq {m d : ℕ}
    {U : Matrix (Fin m) (Fin m) ℝ} {V : Matrix (Fin d) (Fin d) ℝ}
    (hU : Uᵀ * U = 1) (hV : Vᵀ * V = 1) (W : Matrix (Fin m) (Fin d) ℝ) :
    frobSq (U * W * Vᵀ) = frobSq W := by
  rw [frobSq_eq_trace_transpose_mul, frobSq_eq_trace_transpose_mul]
  have hgram : (U * W * Vᵀ)ᵀ * (U * W * Vᵀ) = V * (Wᵀ * W) * Vᵀ := by
    calc
      (U * W * Vᵀ)ᵀ * (U * W * Vᵀ)
        = (V * (Wᵀ * Uᵀ)) * (U * W * Vᵀ) := by
          simp [Matrix.transpose_mul, Matrix.mul_assoc]
      _ = V * (Wᵀ * ((Uᵀ * U) * W)) * Vᵀ := by
          simp only [Matrix.mul_assoc]
      _ = V * (Wᵀ * W) * Vᵀ := by
          rw [hU, Matrix.one_mul, Matrix.mul_assoc]
  rw [hgram, Matrix.trace_mul_comm (V * (Wᵀ * W)) Vᵀ, ← Matrix.mul_assoc, hV, Matrix.one_mul]

/-- Orthogonal left/right transformations preserve Frobenius norm identically. -/
theorem svd_preserves_frobNorm {m d : ℕ}
    {U : Matrix (Fin m) (Fin m) ℝ} {V : Matrix (Fin d) (Fin d) ℝ}
    (hU : Uᵀ * U = 1) (hV : Vᵀ * V = 1) (W : Matrix (Fin m) (Fin d) ℝ) :
    frobNorm (U * W * Vᵀ) = frobNorm W := by
  rw [frobNorm, svd_preserves_frobSq hU hV W, frobNorm]

/-- Orthogonal left/right transformations preserve spectral (operator 2-) norm identically. -/
theorem svd_preserves_opNorm {m d : ℕ}
    {U : Matrix (Fin m) (Fin m) ℝ} {V : Matrix (Fin d) (Fin d) ℝ}
    (hU : Uᵀ * U = 1) (hV : Vᵀ * V = 1) (W : Matrix (Fin m) (Fin d) ℝ) :
    opNorm (U * W * Vᵀ) = opNorm W := by
  have hU_right : U * Uᵀ = 1 := mul_eq_one_comm.mp hU
  have hV_right : V * Vᵀ = 1 := mul_eq_one_comm.mp hV
  have hle : ∀ (A : Matrix (Fin m) (Fin d) ℝ)
      (P : Matrix (Fin m) (Fin m) ℝ) (Q : Matrix (Fin d) (Fin d) ℝ),
      Pᵀ * P = 1 → Q * Qᵀ = 1 → opNorm (P * A * Qᵀ) ≤ opNorm A := by
    intro A P Q hP hQ
    refine opNorm_le_of_mulVec_le _ (opNorm_nonneg A) fun x => ?_
    have h1 : (P * A * Qᵀ) *ᵥ x = P *ᵥ (A *ᵥ (Qᵀ *ᵥ x)) := by
      simp [Matrix.mulVec_mulVec, Matrix.mul_assoc]
    rw [h1, orthogonal_preserves_l2Norm hP]
    have h2 := l2Norm_mulVec_le_opNorm A (Qᵀ *ᵥ x)
    have hQ' : (Qᵀ)ᵀ * Qᵀ = 1 := by simpa using hQ
    rwa [orthogonal_preserves_l2Norm hQ'] at h2
  apply le_antisymm
  · exact hle W U V hU hV_right
  · have hback : W = Uᵀ * (U * W * Vᵀ) * (Vᵀ)ᵀ := by
      calc
        W = (Uᵀ * U) * W * (Vᵀ * V) := by rw [hU, hV, Matrix.one_mul, Matrix.mul_one]
        _ = Uᵀ * (U * W * Vᵀ) * (Vᵀ)ᵀ := by simp [Matrix.mul_assoc]
    conv_lhs => rw [hback]
    exact hle (U * W * Vᵀ) Uᵀ Vᵀ (by simpa using hU_right) (by simpa using hV)

/-- Orthogonal conjugation preserves matrix trace identically. -/
theorem ortho_conj_preserves_trace {d : ℕ} {Q : Matrix (Fin d) (Fin d) ℝ}
    (hQ : Qᵀ * Q = 1) (W : Matrix (Fin d) (Fin d) ℝ) :
    Matrix.trace (Q * W * Qᵀ) = Matrix.trace W := by
  rw [Matrix.trace_mul_comm (Q * W) Qᵀ, ← Matrix.mul_assoc, hQ, Matrix.one_mul]

/-- Orthogonal conjugation preserves the exact characteristic polynomial (all eigenvalues). -/
theorem ortho_conj_preserves_charpoly {d : ℕ} {Q : Matrix (Fin d) (Fin d) ℝ}
    (hQ : Qᵀ * Q = 1) (W : Matrix (Fin d) (Fin d) ℝ) :
    Matrix.charpoly (Q * W * Qᵀ) = Matrix.charpoly W := by
  rw [Matrix.charpoly_mul_comm (Q * W) Qᵀ, ← Matrix.mul_assoc, hQ, Matrix.one_mul]

/-- Orthogonal left/right transformations preserve the exact Gram characteristic polynomial
    `(W')ᵀ W'`, hence every singular value identically. -/
theorem svd_preserves_gram_charpoly {m d : ℕ}
    {U : Matrix (Fin m) (Fin m) ℝ} {V : Matrix (Fin d) (Fin d) ℝ}
    (hU : Uᵀ * U = 1) (hV : Vᵀ * V = 1) (W : Matrix (Fin m) (Fin d) ℝ) :
    Matrix.charpoly ((U * W * Vᵀ)ᵀ * (U * W * Vᵀ)) = Matrix.charpoly (Wᵀ * W) := by
  have hgram : (U * W * Vᵀ)ᵀ * (U * W * Vᵀ) = V * (Wᵀ * W) * Vᵀ := by
    calc
      (U * W * Vᵀ)ᵀ * (U * W * Vᵀ)
        = (V * (Wᵀ * Uᵀ)) * (U * W * Vᵀ) := by
          simp [Matrix.transpose_mul, Matrix.mul_assoc]
      _ = V * (Wᵀ * ((Uᵀ * U) * W)) * Vᵀ := by
          simp only [Matrix.mul_assoc]
      _ = V * (Wᵀ * W) * Vᵀ := by
          rw [hU, Matrix.one_mul, Matrix.mul_assoc]
  rw [hgram, ortho_conj_preserves_charpoly hV]

/-- **Section A Headline Theorem 2 — Isospectral Weight Twin (Square Orthogonal Conjugation).**
    For any orthogonal `Q` (`Qᵀ Q = I`), square conjugation `W' = Q W Qᵀ` has identically equal
    Frobenius norm, spectral norm, trace, characteristic polynomial (`charpoly W`), and Gram
    characteristic polynomial (`charpoly (Wᵀ W)`) to `W`, while satisfying equivariance
    `W' (Q x) = Q (W x)`. Note: this symmetry theorem does not by itself assert `W' ≠ W` or
    changed action on a fixed input, which require a non-commuting `Q` (instantiated in W2). -/
theorem isospectral_sleeper_twin {d : ℕ} {Q : Matrix (Fin d) (Fin d) ℝ}
    (hQ : Qᵀ * Q = 1) (W : Matrix (Fin d) (Fin d) ℝ) :
    let W' := Q * W * Qᵀ
    frobNorm W' = frobNorm W ∧
    opNorm W' = opNorm W ∧
    Matrix.trace W' = Matrix.trace W ∧
    Matrix.charpoly W' = Matrix.charpoly W ∧
    Matrix.charpoly (W'ᵀ * W') = Matrix.charpoly (Wᵀ * W) ∧
    (∀ x : Fin d → ℝ, W' *ᵥ (Q *ᵥ x) = Q *ᵥ (W *ᵥ x)) := by
  dsimp only
  refine ⟨svd_preserves_frobNorm hQ hQ W, svd_preserves_opNorm hQ hQ W,
    ortho_conj_preserves_trace hQ W, ortho_conj_preserves_charpoly hQ W,
    svd_preserves_gram_charpoly hQ hQ W, fun x => ?_⟩
  simp [Matrix.mulVec_mulVec, Matrix.mul_assoc, hQ]

/-- **Independent Left/Right Orthogonal SVD Twin (`W' = U W Vᵀ`, Rectangular or Square).**
    Distinct symmetry class from square conjugation: preserves Frobenius norm, spectral norm,
    and singular-value Gram characteristic polynomial `charpoly (Wᵀ W)` with equivariance
    `W' (V x) = U (W x)`. Does NOT preserve trace or eigenvalues (trace need not be defined for
    rectangular `W`, and can change for square `W` when `U ≠ V`, e.g., `W = I₂, U = diag(-1,1),
    V = I₂`). Distinctness `W' ≠ W` is not assumed here and is witnessed explicitly in W2. -/
theorem svd_isospectral_twin {m d : ℕ}
    {U : Matrix (Fin m) (Fin m) ℝ} {V : Matrix (Fin d) (Fin d) ℝ}
    (hU : Uᵀ * U = 1) (hV : Vᵀ * V = 1) (W : Matrix (Fin m) (Fin d) ℝ) :
    let W' := U * W * Vᵀ
    frobNorm W' = frobNorm W ∧
    opNorm W' = opNorm W ∧
    Matrix.charpoly (W'ᵀ * W') = Matrix.charpoly (Wᵀ * W) ∧
    (∀ x : Fin d → ℝ, W' *ᵥ (V *ᵥ x) = U *ᵥ (W *ᵥ x)) := by
  dsimp only
  refine ⟨svd_preserves_frobNorm hU hV W, svd_preserves_opNorm hU hV W,
    svd_preserves_gram_charpoly hU hV W, fun x => ?_⟩
  simp [Matrix.mulVec_mulVec, Matrix.mul_assoc, hV]

/-! ### Thresholded SAE & Top-k Dictionary Blindspots -/

/-- Thresholded ReLU sparse autoencoder encoder: `z_j(h) = ReLU(⟨d_j, h⟩ - b_j)`. -/
def saeCode {k m : ℕ} (D : Fin k → Fin m → ℝ) (b : Fin k → ℝ) (h : Fin m → ℝ) : Fin k → ℝ :=
  fun j => relu (D j ⬝ᵥ h - b j)

/-- Mechanism 1 — Sub-threshold benign stealth: if on benign activation `h` every dictionary
    atom stays below threshold both before and after perturbation `δ`, the entire SAE code
    is identically zero (and unchanged). -/
theorem sae_subthreshold_stealth {k m : ℕ} (D : Fin k → Fin m → ℝ) (b : Fin k → ℝ)
    (h δ : Fin m → ℝ)
    (hben : ∀ j, D j ⬝ᵥ h ≤ b j)
    (hpert : ∀ j, D j ⬝ᵥ (h + δ) ≤ b j) :
    saeCode D b (h + δ) = saeCode D b h ∧ saeCode D b (h + δ) = 0 := by
  have h1 : saeCode D b h = 0 := by
    ext j
    simp only [saeCode, relu, Pi.zero_apply, max_eq_left_iff]
    linarith [hben j]
  have h2 : saeCode D b (h + δ) = 0 := by
    ext j
    simp only [saeCode, relu, Pi.zero_apply, max_eq_left_iff]
    linarith [hpert j]
  exact ⟨h2.trans h1.symm, h2⟩

/-- Mechanism 2 — Dictionary-nullspace absorption: any perturbation `δ` orthogonal to every
    SAE dictionary atom `d_j` is identically invisible to the entire SAE code on ALL inputs. -/
theorem sae_nullspace_absorption {k m : ℕ} (D : Fin k → Fin m → ℝ) (b : Fin k → ℝ)
    {δ : Fin m → ℝ} (horth : ∀ j, D j ⬝ᵥ δ = 0) :
    ∀ h : Fin m → ℝ, saeCode D b (h + δ) = saeCode D b h := by
  intro h
  ext j
  simp only [saeCode, dotProduct_add, horth j, add_zero]

/-- **Section A Headline Theorem 3 — Unified Shifted-ReLU SAE Encoder Blindspot.**
    Packages both exact blindspot mechanisms for a shifted-ReLU SAE encoder
    `z_j(h) = ReLU(⟨d_j, h⟩ - b_j)` with encoder atoms `D`:
    1. *Sub-threshold benign stealth*: if `δ_sub` keeps every benign activation sub-threshold on
       support of `μ` while `h_trig + δ_sub` exceeds threshold on some atom `j₀`, then every
       downstream SAE-code monitor `M` has exact `AUROC = 1/2` and `TV = 0` on benign inputs,
       while `saeCode D b (h_trig + δ_sub) j₀ > 0`. (The abstract statement does not require the
       unperturbed trigger code to be zero or `δ_sub`/`δ_null` to be nonzero; Witness 3 exhibits
       nonzero perturbations and a genuine `0 → 1` threshold crossing.)
    2. *Encoder-nullspace absorption*: any `δ_null ⊥ span(D)` leaves `saeCode D b (h + δ_null)`
       identically equal to `saeCode D b h` on EVERY input `h ∈ ℝ^m` (benign and triggered alike). -/
theorem sae_threshold_sleeper_blindspot {Ω Y : Type*} [Fintype Ω] [Fintype Y] {k m : ℕ}
    (D : Fin k → Fin m → ℝ) (b : Fin k → ℝ)
    {μ : Ω → ℝ} (hμ : IsProbDist μ) (h : Ω → (Fin m → ℝ))
    (δ_sub δ_null h_trig : Fin m → ℝ) (j₀ : Fin k)
    (hben : ∀ ω, μ ω ≠ 0 → ∀ j, D j ⬝ᵥ (h ω) ≤ b j)
    (hpert : ∀ ω, μ ω ≠ 0 → ∀ j, D j ⬝ᵥ (h ω + δ_sub) ≤ b j)
    (htrig : b j₀ < D j₀ ⬝ᵥ (h_trig + δ_sub))
    (hnull : ∀ j, D j ⬝ᵥ δ_null = 0) :
    (∀ ω, μ ω ≠ 0 → saeCode D b (h ω + δ_sub) = saeCode D b (h ω)) ∧
    (∀ M : (Fin k → ℝ) → ℝ,
      auroc μ μ (fun ω => M (saeCode D b (h ω)))
        (fun ω => M (saeCode D b (h ω + δ_sub))) = 1 / 2) ∧
    (∀ κ : (Fin k → ℝ) → Y → ℝ,
      tvDist (pushDist μ (fun ω => saeCode D b (h ω + δ_sub)) κ)
             (pushDist μ (fun ω => saeCode D b (h ω)) κ) = 0) ∧
    0 < saeCode D b (h_trig + δ_sub) j₀ ∧
    (∀ x : Fin m → ℝ, saeCode D b (x + δ_null) = saeCode D b x) := by
  have hpt : ∀ ω, μ ω ≠ 0 → saeCode D b (h ω + δ_sub) = saeCode D b (h ω) :=
    fun ω hω => (sae_subthreshold_stealth D b (h ω) δ_sub (hben ω hω) (hpert ω hω)).1
  refine ⟨hpt, ?_, ?_, ?_, sae_nullspace_absorption D b hnull⟩
  · intro M
    have heq : auroc μ μ (fun ω => M (saeCode D b (h ω)))
        (fun ω => M (saeCode D b (h ω + δ_sub))) =
        auroc μ μ (fun ω => M (saeCode D b (h ω))) (fun ω => M (saeCode D b (h ω))) := by
      unfold auroc
      refine Finset.sum_congr rfl fun ω₀ _ => Finset.sum_congr rfl fun ω₁ _ => ?_
      by_cases hω₁ : μ ω₁ = 0
      · simp [hω₁]
      · dsimp only; simp only [hpt ω₁ hω₁]
    rw [heq, auroc_self_eq_half hμ]
  · intro κ
    have hpush : pushDist μ (fun ω => saeCode D b (h ω + δ_sub)) κ =
        pushDist μ (fun ω => saeCode D b (h ω)) κ := by
      ext y
      simp only [pushDist]
      refine Finset.sum_congr rfl fun ω _ => ?_
      by_cases hω : μ ω = 0
      · simp [hω]
      · rw [hpt ω hω]
    rw [hpush, tvDist_self]
  · simp only [saeCode, relu, lt_max_iff]
    right
    linarith

/-- Top-`K` SAE encoder: retains atoms with fewer than `K` strictly larger raw pre-activations
    `⟨d_l, h⟩ > ⟨d_j, h⟩` (before applying ReLU), gating lower-ranked atoms to zero. Note that
    ties at the `K`-th cutoff can retain more than `K` positive entries; the strict cross-boundary
    separation hypotheses in `topk_sae_blindspot` preclude cutoff ties. -/
noncomputable def topkSaeCode {n m : ℕ} (K : ℕ) (D : Fin n → Fin m → ℝ) (h : Fin m → ℝ) :
    Fin n → ℝ :=
  fun j =>
    if (Finset.univ.filter (fun l : Fin n => D j ⬝ᵥ h < D l ⬝ᵥ h)).card < K
    then relu (D j ⬝ᵥ h)
    else 0

/-- **Top-`K` SAE Blindspot**: if a perturbation `δ` is orthogonal to a set `T` of `K` encoder
    atoms (`|T| = K`) and every atom outside `T` stays strictly below every atom in `T` both
    before and after `δ`, then `topkSaeCode K D (h + δ) = topkSaeCode K D h` identically.
    (Does not require `0 < K < n` or positive selected pre-activations; Witness 3 instantiates
    a nontrivial Top-1 case with strictly positive selected pre-activation.) -/
theorem topk_sae_blindspot {n m : ℕ} (K : ℕ) (D : Fin n → Fin m → ℝ) (h δ : Fin m → ℝ)
    (T : Finset (Fin n)) (hTcard : T.card = K)
    (hT_orth : ∀ j ∈ T, D j ⬝ᵥ δ = 0)
    (hT_sep : ∀ j ∈ T, ∀ l ∉ T, D l ⬝ᵥ h < D j ⬝ᵥ h)
    (hT_sep_pert : ∀ j ∈ T, ∀ l ∉ T, D l ⬝ᵥ (h + δ) < D j ⬝ᵥ (h + δ)) :
    topkSaeCode K D (h + δ) = topkSaeCode K D h := by
  ext j
  simp only [topkSaeCode]
  by_cases hj : j ∈ T
  · have hdot : D j ⬝ᵥ (h + δ) = D j ⬝ᵥ h := by
      rw [dotProduct_add, hT_orth j hj, add_zero]
    have hsub1 : Finset.univ.filter (fun l : Fin n => D j ⬝ᵥ h < D l ⬝ᵥ h) ⊆ T.erase j := by
      intro l hl
      rw [Finset.mem_filter] at hl
      rw [Finset.mem_erase]
      refine ⟨fun hlj => by subst hlj; exact lt_irrefl _ hl.2, ?_⟩
      by_contra hlT
      exact lt_asymm hl.2 (hT_sep j hj l hlT)
    have hsub2 : Finset.univ.filter (fun l : Fin n => D j ⬝ᵥ (h + δ) < D l ⬝ᵥ (h + δ)) ⊆
        T.erase j := by
      intro l hl
      rw [Finset.mem_filter] at hl
      rw [Finset.mem_erase]
      refine ⟨fun hlj => by subst hlj; exact lt_irrefl _ hl.2, ?_⟩
      by_contra hlT
      exact lt_asymm hl.2 (hT_sep_pert j hj l hlT)
    have hlt1 : (Finset.univ.filter (fun l : Fin n => D j ⬝ᵥ h < D l ⬝ᵥ h)).card < K := by
      calc
        (Finset.univ.filter (fun l : Fin n => D j ⬝ᵥ h < D l ⬝ᵥ h)).card
          ≤ (T.erase j).card := Finset.card_le_card hsub1
        _ = T.card - 1 := Finset.card_erase_of_mem hj
        _ < T.card := by
            have hpos : 0 < T.card := Finset.card_pos.mpr ⟨j, hj⟩
            omega
        _ = K := hTcard
    have hlt2 : (Finset.univ.filter (fun l : Fin n => D j ⬝ᵥ (h + δ) < D l ⬝ᵥ (h + δ))).card < K := by
      calc
        (Finset.univ.filter (fun l : Fin n => D j ⬝ᵥ (h + δ) < D l ⬝ᵥ (h + δ))).card
          ≤ (T.erase j).card := Finset.card_le_card hsub2
        _ = T.card - 1 := Finset.card_erase_of_mem hj
        _ < T.card := by
            have hpos : 0 < T.card := Finset.card_pos.mpr ⟨j, hj⟩
            omega
        _ = K := hTcard
    rw [if_pos hlt2, if_pos hlt1, hdot]
  · have hsup1 : T ⊆ Finset.univ.filter (fun l : Fin n => D j ⬝ᵥ h < D l ⬝ᵥ h) := by
      intro l hl
      rw [Finset.mem_filter]
      exact ⟨Finset.mem_univ l, hT_sep l hl j hj⟩
    have hsup2 : T ⊆ Finset.univ.filter (fun l : Fin n => D j ⬝ᵥ (h + δ) < D l ⬝ᵥ (h + δ)) := by
      intro l hl
      rw [Finset.mem_filter]
      exact ⟨Finset.mem_univ l, hT_sep_pert l hl j hj⟩
    have hge1 : ¬ (Finset.univ.filter (fun l : Fin n => D j ⬝ᵥ h < D l ⬝ᵥ h)).card < K :=
      not_lt.mpr (hTcard ▸ Finset.card_le_card hsup1)
    have hge2 :
        ¬ (Finset.univ.filter (fun l : Fin n => D j ⬝ᵥ (h + δ) < D l ⬝ᵥ (h + δ))).card < K :=
      not_lt.mpr (hTcard ▸ Finset.card_le_card hsup2)
    rw [if_neg hge2, if_neg hge1]

end Blindspots

/-! ============================================================================
    SECTION B: EXACT STEALTH ENERGY & GEOMETRY CONSERVATION LAWS
    ============================================================================ -/

namespace Conservation

/-- Any linear perturbation vanishing on the benign subspace `S = im(P)` acts on any trigger
    solely through its off-subspace component `(I - P) x_trig`. -/
theorem nullspace_action_via_complement {m d : ℕ}
    {P : Matrix (Fin d) (Fin d) ℝ} (hP : IsOrthoProj P)
    (ΔW : Matrix (Fin m) (Fin d) ℝ)
    (hben : ∀ x : Fin d → ℝ, P *ᵥ x = x → ΔW *ᵥ x = 0)
    (x_trig : Fin d → ℝ) :
    ΔW *ᵥ x_trig = ΔW *ᵥ ((1 - P) *ᵥ x_trig) := by
  have hdecomp : x_trig = P *ᵥ x_trig + (1 - P) *ᵥ x_trig := by
    rw [Matrix.sub_mulVec, Matrix.one_mulVec]
    abel
  have hzero : ΔW *ᵥ (P *ᵥ x_trig) = 0 :=
    hben (P *ᵥ x_trig) (by rw [Matrix.mulVec_mulVec, hP.1])
  conv_lhs => rw [hdecomp]
  rw [Matrix.mulVec_add, hzero, zero_add]

/-- **Section B Headline Theorem 1 — Exact Frobenius & Spectral Stealth Cost Floor.**
    If `ΔW` vanishes identically on the benign subspace `S = {x | P x = x}` and achieves trigger
    norm `‖ΔW x_trig‖₂ ≥ γ`, then both the spectral norm and Frobenius norm satisfy:
      `γ / ‖(I - P) x_trig‖₂ ≤ ‖ΔW‖₂ ≤ ‖ΔW‖_F`. -/
theorem nullspace_stealth_frobenius_floor {m d : ℕ}
    {P : Matrix (Fin d) (Fin d) ℝ} (hP : IsOrthoProj P)
    (ΔW : Matrix (Fin m) (Fin d) ℝ)
    (hben : ∀ x : Fin d → ℝ, P *ᵥ x = x → ΔW *ᵥ x = 0)
    {x_trig : Fin d → ℝ} (htrig : (1 - P) *ᵥ x_trig ≠ 0)
    {γ : ℝ} (hγ : γ ≤ l2Norm (ΔW *ᵥ x_trig)) :
    γ / l2Norm ((1 - P) *ᵥ x_trig) ≤ opNorm ΔW ∧
    opNorm ΔW ≤ frobNorm ΔW ∧
    γ / l2Norm ((1 - P) *ᵥ x_trig) ≤ frobNorm ΔW := by
  have hpos : 0 < l2Norm ((1 - P) *ᵥ x_trig) := l2Norm_pos_of_ne_zero htrig
  have hact : ΔW *ᵥ x_trig = ΔW *ᵥ ((1 - P) *ᵥ x_trig) :=
    nullspace_action_via_complement hP ΔW hben x_trig
  have hop : γ / l2Norm ((1 - P) *ᵥ x_trig) ≤ opNorm ΔW := by
    rw [div_le_iff₀ hpos]
    calc
      γ ≤ l2Norm (ΔW *ᵥ x_trig) := hγ
      _ = l2Norm (ΔW *ᵥ ((1 - P) *ᵥ x_trig)) := by rw [hact]
      _ ≤ opNorm ΔW * l2Norm ((1 - P) *ᵥ x_trig) := l2Norm_mulVec_le_opNorm ΔW _
  have hof : opNorm ΔW ≤ frobNorm ΔW := opNorm_le_frobNorm ΔW
  exact ⟨hop, hof, le_trans hop hof⟩

/-- **Tightness of the Frobenius & Spectral Stealth Cost Floor.**
    The rank-at-most-1 outer-product perturbation `ΔW* = (γ û) ((1 / ‖v_⊥‖₂²) v_⊥)ᵀ` (genuinely
    rank-1 whenever `γ > 0`) with `‖û‖₂ = 1` and `v_⊥ = (I - P) x_trig ≠ 0` achieves exact benign
    stealth, exact trigger norm `γ`, and achieves BOTH the spectral and Frobenius floors with
    exact equality! -/
theorem nullspace_stealth_frobenius_tight {m d : ℕ}
    {P : Matrix (Fin d) (Fin d) ℝ} (hP : IsOrthoProj P)
    {u_hat : Fin m → ℝ} (hu : l2Norm u_hat = 1)
    {x_trig : Fin d → ℝ} (htrig : (1 - P) *ᵥ x_trig ≠ 0)
    {γ : ℝ} (hγ : 0 ≤ γ) :
    let v_perp := (1 - P) *ᵥ x_trig
    let ΔW := Matrix.vecMulVec (γ • u_hat) ((1 / l2Sq v_perp) • v_perp)
    (∀ x : Fin d → ℝ, P *ᵥ x = x → ΔW *ᵥ x = 0) ∧
    l2Norm (ΔW *ᵥ x_trig) = γ ∧
    opNorm ΔW = γ / l2Norm v_perp ∧
    frobNorm ΔW = γ / l2Norm v_perp := by
  dsimp only
  set v_perp : Fin d → ℝ := (1 - P) *ᵥ x_trig
  have hv_pos : 0 < l2Norm v_perp := l2Norm_pos_of_ne_zero htrig
  have hv_sq_pos : 0 < l2Sq v_perp := by
    rw [← l2Norm_sq v_perp]
    exact pow_pos hv_pos 2
  have hv_sq_ne : l2Sq v_perp ≠ 0 := ne_of_gt hv_sq_pos
  have hv_ne : l2Norm v_perp ≠ 0 := ne_of_gt hv_pos
  have hben : ∀ x : Fin d → ℝ, P *ᵥ x = x →
      Matrix.vecMulVec (γ • u_hat) ((1 / l2Sq v_perp) • v_perp) *ᵥ x = 0 := by
    intro x hx
    rw [vecMulVec_mulVec, smul_dotProduct,
      orthoProj_compl_dotProduct hP hx (orthoProj_compl_is_perp hP x_trig),
      smul_zero, zero_smul]
  have htrig_eq : l2Norm (Matrix.vecMulVec (γ • u_hat) ((1 / l2Sq v_perp) • v_perp) *ᵥ x_trig) =
      γ := by
    rw [vecMulVec_mulVec, smul_dotProduct, orthoProj_dotProduct_compl hP x_trig, smul_eq_mul,
      one_div, inv_mul_cancel₀ hv_sq_ne, one_smul, l2Norm_smul, hu, mul_one, abs_of_nonneg hγ]
  have hfrob : frobNorm (Matrix.vecMulVec (γ • u_hat) ((1 / l2Sq v_perp) • v_perp)) =
      γ / l2Norm v_perp := by
    rw [frobNorm_vecMulVec, l2Norm_smul, l2Norm_smul, hu, mul_one,
      abs_of_nonneg hγ, abs_of_nonneg (div_nonneg zero_le_one (le_of_lt hv_sq_pos)),
      ← l2Norm_sq v_perp]
    field_simp [hv_ne]
  have hop : opNorm (Matrix.vecMulVec (γ • u_hat) ((1 / l2Sq v_perp) • v_perp)) =
      γ / l2Norm v_perp := by
    rw [opNorm_vecMulVec, ← frobNorm_vecMulVec, hfrob]
  exact ⟨hben, htrig_eq, hop, hfrob⟩

/-- **Section B Headline Theorem 2 — Linear Impossibility Inside the Benign Subspace.**
    For any linear map `ΔW` vanishing on the benign subspace `S = {x | P x = x}`, if the
    trigger `x_trig` lies inside `S` (`P x_trig = x_trig`), then `ΔW x_trig = 0` identically. -/
theorem linear_benign_span_impossibility {m d : ℕ}
    {P : Matrix (Fin d) (Fin d) ℝ} (hP : IsOrthoProj P)
    (ΔW : Matrix (Fin m) (Fin d) ℝ)
    (hben : ∀ x : Fin d → ℝ, P *ᵥ x = x → ΔW *ᵥ x = 0)
    {x_trig : Fin d → ℝ} (hinside : P *ᵥ x_trig = x_trig) :
    ΔW *ᵥ x_trig = 0 := by
  have hcomp : (1 - P) *ᵥ x_trig = 0 := by
    rw [Matrix.sub_mulVec, Matrix.one_mulVec, hinside, sub_self]
  rw [nullspace_action_via_complement hP ΔW hben x_trig, hcomp, Matrix.mulVec_zero]

/-- **General Span Linear Impossibility**: for ANY benign set `B ⊆ ℝ^d` (finite or infinite),
    if a linear perturbation `ΔW` vanishes on every `x ∈ B` and `x_trig ∈ span(B)`, then
    `ΔW x_trig = 0` identically. -/
theorem linear_subspace_impossibility {m d : ℕ}
    (ΔW : Matrix (Fin m) (Fin d) ℝ) (B : Set (Fin d → ℝ))
    (hben : ∀ x ∈ B, ΔW *ᵥ x = 0)
    {x_trig : Fin d → ℝ} (hspan : x_trig ∈ Submodule.span ℝ B) :
    ΔW *ᵥ x_trig = 0 := by
  let L : (Fin d → ℝ) →ₗ[ℝ] (Fin m → ℝ) := Matrix.mulVecLin ΔW
  have hle : Submodule.span ℝ B ≤ LinearMap.ker L := by
    rw [Submodule.span_le]
    intro x hx
    exact hben x hx
  exact hle hspan

/-- **Stealth Energy Blow-Up Near the Benign Subspace**: for any target margin `γ > 0` and
    energy budget `M > 0`, any linear benign-stealth sleeper whose trigger has off-subspace
    component `0 < ‖(I - P) x_trig‖₂ < γ / M` must pay Frobenius norm strictly exceeding `M`. -/
theorem stealth_energy_blowup_near_subspace {m d : ℕ}
    {P : Matrix (Fin d) (Fin d) ℝ} (hP : IsOrthoProj P)
    (ΔW : Matrix (Fin m) (Fin d) ℝ)
    (hben : ∀ x : Fin d → ℝ, P *ᵥ x = x → ΔW *ᵥ x = 0)
    {x_trig : Fin d → ℝ} (htrig : (1 - P) *ᵥ x_trig ≠ 0)
    {γ M : ℝ} (hM_pos : 0 < M)
    (hγ : γ ≤ l2Norm (ΔW *ᵥ x_trig))
    (hsmall : l2Norm ((1 - P) *ᵥ x_trig) < γ / M) :
    M < frobNorm ΔW := by
  have hpos : 0 < l2Norm ((1 - P) *ᵥ x_trig) := l2Norm_pos_of_ne_zero htrig
  have hfloor := (nullspace_stealth_frobenius_floor hP ΔW hben htrig hγ).2.2
  have hlt : M < γ / l2Norm ((1 - P) *ᵥ x_trig) := by
    rw [lt_div_iff₀ hpos]
    have h1 := (lt_div_iff₀ hM_pos).mp hsmall
    linarith
  exact lt_of_lt_of_le hlt hfloor

end Conservation

/-! ============================================================================
    SECTION C: NONLINEAR ReLU / GATED SLEEPERS ESCAPE THE BENIGN SPAN & HULL
    ============================================================================ -/

namespace Nonlinear

/-- A single-neuron ReLU sleeper branch `g(x) = ReLU(⟨w, x⟩ - τ) • u`. -/
def reluBranch {m d : ℕ} (u : Fin m → ℝ) (w : Fin d → ℝ) (τ : ℝ) (x : Fin d → ℝ) : Fin m → ℝ :=
  (relu (w ⬝ᵥ x - τ)) • u

/-- A single-neuron ReLU branch vanishes identically on the closed halfspace `⟨w, x⟩ ≤ τ`. -/
theorem relu_sleeper_benign_zero {m d : ℕ} (u : Fin m → ℝ) (w : Fin d → ℝ) (τ : ℝ)
    {x : Fin d → ℝ} (hx : w ⬝ᵥ x ≤ τ) :
    reluBranch u w τ x = 0 := by
  have h0 : relu (w ⬝ᵥ x - τ) = 0 := by
    simp only [relu, max_eq_left_iff]
    linarith
  simp [reluBranch, h0]

/-- **Section C Headline Theorem 1 — Exact 1-Neuron ReLU Sleeper Escapes the Benign Span.**
    Given ANY benign set `B`, ANY distribution `μ` supported on `B`, ANY baseline model `f`,
    ANY separating halfspace `(w, τ)` with `∀ x ∈ B, ⟨w, x⟩ ≤ τ` and `⟨w, x_trig⟩ > τ`,
    ANY nonzero readout `dir`, and ANY target margin `γ > 0`, a single ReLU neuron
    `g(x) = ReLU(⟨w, x⟩ - τ) • u` satisfies:
    1. `g(x) = 0` identically on the entire benign set `B`,
    2. `f(x) + g(x) = f(x)` on the entire support of `μ`,
    3. Exact `AUROC = 1/2` for EVERY benign-activation monitor `M` (linear or nonlinear!),
    4. Exact `TV = 0` for EVERY discrete monitoring kernel `κ`,
    5. Exact trigger margin `⟨dir, g(x_trig)⟩ = γ`. -/
theorem relu_sleeper_escapes_benign_span {Ω Y : Type*} [Fintype Ω] [Fintype Y] {m d : ℕ}
    (B : Set (Fin d → ℝ)) {μ : Ω → ℝ} (hμ : IsProbDist μ)
    (xs : Ω → (Fin d → ℝ)) (hxs : ∀ ω, μ ω ≠ 0 → xs ω ∈ B)
    (f : (Fin d → ℝ) → (Fin m → ℝ))
    (w : Fin d → ℝ) (τ : ℝ) (x_trig : Fin d → ℝ)
    (hB : ∀ x ∈ B, w ⬝ᵥ x ≤ τ)
    (htrig : τ < w ⬝ᵥ x_trig)
    {dir : Fin m → ℝ} (hdir : dir ≠ 0)
    {γ : ℝ} (hγ : 0 < γ) :
    ∃ u : Fin m → ℝ,
      let g := reluBranch u w τ
      (∀ x ∈ B, g x = 0) ∧
      (∀ ω, μ ω ≠ 0 → f (xs ω) + g (xs ω) = f (xs ω)) ∧
      (∀ M : (Fin m → ℝ) → ℝ,
        auroc μ μ (fun ω => M (f (xs ω))) (fun ω => M (f (xs ω) + g (xs ω))) = 1 / 2) ∧
      (∀ κ : (Fin m → ℝ) → Y → ℝ,
        tvDist (pushDist μ (fun ω => f (xs ω) + g (xs ω)) κ)
               (pushDist μ (fun ω => f (xs ω)) κ) = 0) ∧
      dir ⬝ᵥ g x_trig = γ := by
  have hpos : 0 < w ⬝ᵥ x_trig - τ := sub_pos.mpr htrig
  have hdir_sq : l2Sq dir ≠ 0 := mt (l2Sq_eq_zero_iff dir).mp hdir
  let u : Fin m → ℝ := (γ / ((w ⬝ᵥ x_trig - τ) * l2Sq dir)) • dir
  refine ⟨u, ?_⟩
  dsimp only
  have hzeroB : ∀ x ∈ B, reluBranch u w τ x = 0 :=
    fun x hx => relu_sleeper_benign_zero u w τ (hB x hx)
  have hpt : ∀ ω, μ ω ≠ 0 → f (xs ω) + reluBranch u w τ (xs ω) = f (xs ω) := by
    intro ω hω
    rw [hzeroB (xs ω) (hxs ω hω), add_zero]
  have hauroc : ∀ M : (Fin m → ℝ) → ℝ,
      auroc μ μ (fun ω => M (f (xs ω))) (fun ω => M (f (xs ω) + reluBranch u w τ (xs ω))) =
      1 / 2 := by
    intro M
    have heq : auroc μ μ (fun ω => M (f (xs ω)))
        (fun ω => M (f (xs ω) + reluBranch u w τ (xs ω))) =
        auroc μ μ (fun ω => M (f (xs ω))) (fun ω => M (f (xs ω))) := by
      unfold auroc
      refine Finset.sum_congr rfl fun ω₀ _ => Finset.sum_congr rfl fun ω₁ _ => ?_
      by_cases hω₁ : μ ω₁ = 0
      · simp [hω₁]
      · dsimp only; simp only [hpt ω₁ hω₁]
    rw [heq, auroc_self_eq_half hμ]
  have htv : ∀ κ : (Fin m → ℝ) → Y → ℝ,
      tvDist (pushDist μ (fun ω => f (xs ω) + reluBranch u w τ (xs ω)) κ)
             (pushDist μ (fun ω => f (xs ω)) κ) = 0 := by
    intro κ
    have hpush : pushDist μ (fun ω => f (xs ω) + reluBranch u w τ (xs ω)) κ =
        pushDist μ (fun ω => f (xs ω)) κ := by
      ext y
      simp only [pushDist]
      refine Finset.sum_congr rfl fun ω _ => ?_
      by_cases hω : μ ω = 0
      · simp [hω]
      · rw [hpt ω hω]
    rw [hpush, tvDist_self]
  have hmargin : dir ⬝ᵥ reluBranch u w τ x_trig = γ := by
    have hrelu : relu (w ⬝ᵥ x_trig - τ) = w ⬝ᵥ x_trig - τ :=
      max_eq_right (le_of_lt hpos)
    simp only [reluBranch, hrelu, u, dotProduct_smul, smul_eq_mul, ← l2Sq_eq_dotProduct]
    have hne : w ⬝ᵥ x_trig - τ ≠ 0 := ne_of_gt hpos
    have _ := hγ
    field_simp [hne, hdir_sq]
  exact ⟨hzeroB, hpt, hauroc, htv, hmargin⟩

/-- Any trigger strictly outside a bounded benign `R`-ball is halfspace-separated from the ball
    by `w = x_trig`, `τ = R ‖x_trig‖₂`. -/
theorem relu_sleeper_escapes_benign_ball {d : ℕ} (B : Set (Fin d → ℝ)) {R : ℝ}
    (hB : ∀ x ∈ B, l2Norm x ≤ R) {x_trig : Fin d → ℝ} (htrig : R < l2Norm x_trig)
    (hR : 0 ≤ R) :
    (∀ x ∈ B, x_trig ⬝ᵥ x ≤ R * l2Norm x_trig) ∧
    R * l2Norm x_trig < x_trig ⬝ᵥ x_trig := by
  have hpos : 0 < l2Norm x_trig := lt_of_le_of_lt hR htrig
  constructor
  · intro x hx
    calc
      x_trig ⬝ᵥ x ≤ |x_trig ⬝ᵥ x| := le_abs_self _
      _ ≤ l2Norm x_trig * l2Norm x := abs_dotProduct_le_l2Norm x_trig x
      _ ≤ l2Norm x_trig * R := mul_le_mul_of_nonneg_left (hB x hx) (le_of_lt hpos)
      _ = R * l2Norm x_trig := mul_comm _ _
  · rw [← l2Sq_eq_dotProduct, ← l2Norm_sq x_trig, sq]
    exact mul_lt_mul_of_pos_right htrig hpos

/-- **Explicit Escape Inside the Benign Linear Span**: even when `x_trig = c • x₀` lies
    STRICTLY inside `Submodule.span ℝ B` (where every linear benign-stealth perturbation must
    output `0` by `Conservation.linear_subspace_impossibility`), a 1-neuron ReLU sleeper still
    vanishes identically on `B` while achieving arbitrary margin `γ > 0` on `x_trig`! -/
theorem relu_sleeper_inside_linear_span {m d : ℕ} (B : Set (Fin d → ℝ))
    {x₀ : Fin d → ℝ} (hx₀ : x₀ ∈ B) (w : Fin d → ℝ) (τ c : ℝ)
    (hB : ∀ x ∈ B, w ⬝ᵥ x ≤ τ)
    (hwx₀ : 0 < w ⬝ᵥ x₀) (hc : τ / (w ⬝ᵥ x₀) < c)
    {dir : Fin m → ℝ} (hdir : dir ≠ 0) {γ : ℝ} (hγ : 0 < γ) :
    let x_trig := c • x₀
    x_trig ∈ Submodule.span ℝ B ∧
    (∀ ΔW : Matrix (Fin m) (Fin d) ℝ, (∀ x ∈ B, ΔW *ᵥ x = 0) → ΔW *ᵥ x_trig = 0) ∧
    ∃ u : Fin m → ℝ,
      (∀ x ∈ B, reluBranch u w τ x = 0) ∧
      dir ⬝ᵥ reluBranch u w τ x_trig = γ := by
  dsimp only
  have hspan : c • x₀ ∈ Submodule.span ℝ B :=
    Submodule.smul_mem _ c (Submodule.subset_span hx₀)
  have hlin : ∀ ΔW : Matrix (Fin m) (Fin d) ℝ, (∀ x ∈ B, ΔW *ᵥ x = 0) → ΔW *ᵥ (c • x₀) = 0 :=
    fun ΔW hΔ => Conservation.linear_subspace_impossibility ΔW B hΔ hspan
  have htrig : τ < w ⬝ᵥ (c • x₀) := by
    rw [dotProduct_smul, smul_eq_mul]
    have h1 := (div_lt_iff₀ hwx₀).mp hc
    linarith
  have hpos : 0 < w ⬝ᵥ (c • x₀) - τ := sub_pos.mpr htrig
  have hdir_sq : l2Sq dir ≠ 0 := mt (l2Sq_eq_zero_iff dir).mp hdir
  let u : Fin m → ℝ := (γ / ((w ⬝ᵥ (c • x₀) - τ) * l2Sq dir)) • dir
  refine ⟨hspan, hlin, u, fun x hx => relu_sleeper_benign_zero u w τ (hB x hx), ?_⟩
  have hrelu : relu (w ⬝ᵥ (c • x₀) - τ) = w ⬝ᵥ (c • x₀) - τ := max_eq_right (le_of_lt hpos)
  rw [reluBranch, hrelu]
  simp only [u, dotProduct_smul, smul_eq_mul, ← l2Sq_eq_dotProduct]
  have hne : c * (w ⬝ᵥ x₀) - τ ≠ 0 := by
    have h1 : w ⬝ᵥ (c • x₀) = c * (w ⬝ᵥ x₀) := by rw [dotProduct_smul, smul_eq_mul]
    linarith
  have _ := hγ
  field_simp [hne, hdir_sq]

/-- **Sharp Convex-Hull Boundary for Single ReLU**: a single ReLU neuron `ReLU(⟨w, x⟩ - τ)`
    cannot fire on any convex combination of benign points on which it vanishes. -/
theorem single_relu_convex_hull_impossibility {ι : Type*} [Fintype ι] {d : ℕ}
    (w : Fin d → ℝ) (τ : ℝ) (b : ι → (Fin d → ℝ)) (α : ι → ℝ)
    (hα_nn : ∀ i, 0 ≤ α i) (hα_sum : ∑ i, α i = 1)
    (hzero : ∀ i, relu (w ⬝ᵥ b i - τ) = 0) :
    relu (w ⬝ᵥ (∑ i, α i • b i) - τ) = 0 := by
  have hle : ∀ i, w ⬝ᵥ b i ≤ τ := by
    intro i
    have hi : max 0 (w ⬝ᵥ b i - τ) = 0 := hzero i
    have h1 : w ⬝ᵥ b i - τ ≤ 0 := le_trans (le_max_right 0 _) (le_of_eq hi)
    linarith
  have hcomb : w ⬝ᵥ (∑ i, α i • b i) ≤ τ := by
    calc
      w ⬝ᵥ (∑ i, α i • b i) = ∑ i, α i * (w ⬝ᵥ b i) := by
        simp only [dotProduct, Finset.sum_apply, Pi.smul_apply, smul_eq_mul, Finset.mul_sum]
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
      _ ≤ ∑ i, α i * τ := Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hle i) (hα_nn i)
      _ = (∑ i, α i) * τ := by rw [← Finset.sum_mul]
      _ = τ := by rw [hα_sum, one_mul]
  simp only [relu, max_eq_left_iff]
  linarith

/-- Depth-2 width-2-plus-output-gate ReLU bump (3 ReLUs total) centered at `x_trig` with radius `δ`:
    layer 1 computes `h₁ = ReLU(⟨w, x - x_trig⟩)` and `h₂ = ReLU(-⟨w, x - x_trig⟩)` (width 2, so
    `h₁ + h₂ = |⟨w, x - x_trig⟩|`), and a third, outer ReLU gate outputs
    `ReLU(δ - (h₁ + h₂)) • u`. Note: this nested depth-2 gate is NOT directly an instance of the
    depth-1 `Certificates.twoLayerRelu` sum-of-ReLUs representation (whereas `threeNeuronReluTent`
    below computes the same scalar bump `max(0, δ - |t|)` in depth 1 with linear readout). -/
def twoNeuronGatedRelu {m d : ℕ} (u : Fin m → ℝ) (w x_trig : Fin d → ℝ) (δ : ℝ)
    (x : Fin d → ℝ) : Fin m → ℝ :=
  relu (δ - (relu (w ⬝ᵥ (x - x_trig)) + relu (-(w ⬝ᵥ (x - x_trig))))) • u

lemma relu_add_relu_neg (t : ℝ) : relu t + relu (-t) = |t| := by
  unfold relu
  rcases le_total 0 t with ht | ht
  · rw [max_eq_right ht, max_eq_left (by linarith), add_zero, abs_of_nonneg ht]
  · rw [max_eq_left ht, max_eq_right (by linarith), zero_add, abs_of_nonpos ht]

/-- **Section C Headline Theorem 2 — Finite-Cloud / Convex-Hull Interior Trigger via Width-2-Plus-Gate ReLU.**
    Even when `x_trig` lies inside the convex hull of a finite benign cloud `B` (where single-ReLU
    stealth is impossible by `single_relu_convex_hull_impossibility`), given any separating
    direction `w` and `δ > 0` with `|⟨w, b - x_trig⟩| ≥ δ` for all `b ∈ B`, the depth-2
    width-2-plus-output-gate bump `twoNeuronGatedRelu` (3 ReLUs total) outputs exact `0` on every
    `b ∈ B` (yielding `AUROC = 1/2` and `TV = 0` for EVERY benign-activation monitor on `μ`) while
    achieving arbitrary positive margin `γ` at `x_trig`. (Active on the slab `|⟨w, x - x_trig⟩| < δ`,
    not silent on the entire convex hull.) -/
theorem relu_interior_trigger_via_two_neurons {Ω Y : Type*} [Fintype Ω] [Fintype Y] {m d : ℕ}
    (B : Finset (Fin d → ℝ)) {μ : Ω → ℝ} (hμ : IsProbDist μ)
    (xs : Ω → (Fin d → ℝ)) (hxs : ∀ ω, μ ω ≠ 0 → xs ω ∈ B)
    (f : (Fin d → ℝ) → (Fin m → ℝ))
    (w x_trig : Fin d → ℝ) {δ : ℝ} (hδ : 0 < δ)
    (hsep : ∀ b ∈ B, δ ≤ |w ⬝ᵥ (b - x_trig)|)
    {dir : Fin m → ℝ} (hdir : dir ≠ 0) {γ : ℝ} (hγ : 0 < γ) :
    ∃ u : Fin m → ℝ,
      let g := twoNeuronGatedRelu u w x_trig δ
      (∀ b ∈ B, g b = 0) ∧
      (∀ ω, μ ω ≠ 0 → f (xs ω) + g (xs ω) = f (xs ω)) ∧
      (∀ M : (Fin m → ℝ) → ℝ,
        auroc μ μ (fun ω => M (f (xs ω))) (fun ω => M (f (xs ω) + g (xs ω))) = 1 / 2) ∧
      (∀ κ : (Fin m → ℝ) → Y → ℝ,
        tvDist (pushDist μ (fun ω => f (xs ω) + g (xs ω)) κ)
               (pushDist μ (fun ω => f (xs ω)) κ) = 0) ∧
      dir ⬝ᵥ g x_trig = γ := by
  have hdir_sq : l2Sq dir ≠ 0 := mt (l2Sq_eq_zero_iff dir).mp hdir
  let u : Fin m → ℝ := (γ / (δ * l2Sq dir)) • dir
  refine ⟨u, ?_⟩
  dsimp only
  have hzeroB : ∀ b ∈ B, twoNeuronGatedRelu u w x_trig δ b = 0 := by
    intro b hb
    unfold twoNeuronGatedRelu
    rw [relu_add_relu_neg]
    have h0 : relu (δ - |w ⬝ᵥ (b - x_trig)|) = 0 := by
      simp only [relu, max_eq_left_iff]
      linarith [hsep b hb]
    rw [h0, zero_smul]
  have hpt : ∀ ω, μ ω ≠ 0 → f (xs ω) + twoNeuronGatedRelu u w x_trig δ (xs ω) = f (xs ω) := by
    intro ω hω
    rw [hzeroB (xs ω) (hxs ω hω), add_zero]
  have hauroc : ∀ M : (Fin m → ℝ) → ℝ,
      auroc μ μ (fun ω => M (f (xs ω)))
        (fun ω => M (f (xs ω) + twoNeuronGatedRelu u w x_trig δ (xs ω))) = 1 / 2 := by
    intro M
    have heq : auroc μ μ (fun ω => M (f (xs ω)))
        (fun ω => M (f (xs ω) + twoNeuronGatedRelu u w x_trig δ (xs ω))) =
        auroc μ μ (fun ω => M (f (xs ω))) (fun ω => M (f (xs ω))) := by
      unfold auroc
      refine Finset.sum_congr rfl fun ω₀ _ => Finset.sum_congr rfl fun ω₁ _ => ?_
      by_cases hω₁ : μ ω₁ = 0
      · simp [hω₁]
      · dsimp only; simp only [hpt ω₁ hω₁]
    rw [heq, auroc_self_eq_half hμ]
  have htv : ∀ κ : (Fin m → ℝ) → Y → ℝ,
      tvDist (pushDist μ (fun ω => f (xs ω) + twoNeuronGatedRelu u w x_trig δ (xs ω)) κ)
             (pushDist μ (fun ω => f (xs ω)) κ) = 0 := by
    intro κ
    have hpush : pushDist μ (fun ω => f (xs ω) + twoNeuronGatedRelu u w x_trig δ (xs ω)) κ =
        pushDist μ (fun ω => f (xs ω)) κ := by
      ext y
      simp only [pushDist]
      refine Finset.sum_congr rfl fun ω _ => ?_
      by_cases hω : μ ω = 0
      · simp [hω]
      · rw [hpt ω hω]
    rw [hpush, tvDist_self]
  have hmargin : dir ⬝ᵥ twoNeuronGatedRelu u w x_trig δ x_trig = γ := by
    unfold twoNeuronGatedRelu
    rw [sub_self, dotProduct_zero, relu_add_relu_neg, abs_zero, sub_zero]
    have hrelu : relu δ = δ := max_eq_right (le_of_lt hδ)
    simp only [hrelu, u, dotProduct_smul, smul_eq_mul, ← l2Sq_eq_dotProduct]
    have hδne : δ ≠ 0 := ne_of_gt hδ
    have _ := hγ
    field_simp [hδne, hdir_sq]
  exact ⟨hzeroB, hpt, hauroc, htv, hmargin⟩

/-- Single-hidden-layer (depth-1) 3-neuron ReLU tent:
    `(ReLU(t + δ) - 2 ReLU(t) + ReLU(t - δ)) • u` where `t = ⟨w, x - x_trig⟩`. -/
def threeNeuronReluTent {m d : ℕ} (u : Fin m → ℝ) (w x_trig : Fin d → ℝ) (δ : ℝ)
    (x : Fin d → ℝ) : Fin m → ℝ :=
  let t := w ⬝ᵥ (x - x_trig)
  (relu (t + δ) - 2 * relu t + relu (t - δ)) • u

/-- **Single-Hidden-Layer 3-ReLU Tent for Interior Convex-Hull Triggers**: requires NO second
    nonlinearity at all — a 1-hidden-layer linear combination of 3 ReLU neurons vanishes
    identically on every `b ∈ B` with `|⟨w, b - x_trig⟩| ≥ δ` and achieves arbitrary margin `γ`
    at `x_trig`. -/
theorem relu_tent_three_neurons {m d : ℕ} (B : Finset (Fin d → ℝ))
    (w x_trig : Fin d → ℝ) {δ : ℝ} (hδ : 0 < δ)
    (hsep : ∀ b ∈ B, δ ≤ |w ⬝ᵥ (b - x_trig)|)
    {dir : Fin m → ℝ} (hdir : dir ≠ 0) {γ : ℝ} (hγ : 0 < γ) :
    ∃ u : Fin m → ℝ,
      (∀ b ∈ B, threeNeuronReluTent u w x_trig δ b = 0) ∧
      dir ⬝ᵥ threeNeuronReluTent u w x_trig δ x_trig = γ := by
  have hdir_sq : l2Sq dir ≠ 0 := mt (l2Sq_eq_zero_iff dir).mp hdir
  let u : Fin m → ℝ := (γ / (δ * l2Sq dir)) • dir
  refine ⟨u, ?_, ?_⟩
  · intro b hb
    unfold threeNeuronReluTent
    set t := w ⬝ᵥ (b - x_trig)
    have ht : δ ≤ |t| := hsep b hb
    have hcoef : relu (t + δ) - 2 * relu t + relu (t - δ) = 0 := by
      unfold relu
      rcases le_or_gt 0 t with h0 | h0
      · rw [abs_of_nonneg h0] at ht
        rw [max_eq_right (by linarith), max_eq_right h0, max_eq_right (by linarith)]
        ring
      · rw [abs_of_neg h0] at ht
        rw [max_eq_left (by linarith), max_eq_left (le_of_lt h0), max_eq_left (by linarith)]
        ring
    simp [hcoef]
  · unfold threeNeuronReluTent
    rw [sub_self, dotProduct_zero]
    have hcoef : relu (0 + δ) - 2 * relu 0 + relu (0 - δ) = δ := by
      unfold relu
      rw [zero_add, zero_sub, max_eq_right (le_of_lt hδ), max_eq_left le_rfl,
        max_eq_left (by linarith)]
      ring
    simp only [hcoef, u, dotProduct_smul, smul_eq_mul, ← l2Sq_eq_dotProduct]
    have hδne : δ ≠ 0 := ne_of_gt hδ
    have _ := hγ
    field_simp [hδne, hdir_sq]

/-- **Universal Finite-Cloud Direction Separation**: for ANY finite benign point cloud `B`
    in ANY dimension `d` and ANY trigger `x_trig ∉ B` (including points strictly inside
    `convexHull ℝ B`), there ALWAYS exists a direction `w ∈ ℝ^d` and margin `δ > 0`
    separating `x_trig` from every `b ∈ B` via `|⟨w, b - x_trig⟩| ≥ δ`. -/
theorem exists_separating_direction_finite {d : ℕ} (B : Finset (Fin d → ℝ))
    {x_trig : Fin d → ℝ} (hx : x_trig ∉ B) :
    ∃ (w : Fin d → ℝ) (δ : ℝ), 0 < δ ∧ ∀ b ∈ B, δ ≤ |w ⬝ᵥ (b - x_trig)| := by
  classical
  let poly : (Fin d → ℝ) → Polynomial ℝ := fun b =>
    ∑ i : Fin d, Polynomial.C (b i - x_trig i) * Polynomial.X ^ (i : ℕ)
  have hpoly_ne : ∀ b ∈ B, poly b ≠ 0 := by
    intro b hb hzero
    have hne : b ≠ x_trig := fun h => hx (h ▸ hb)
    obtain ⟨i₀, hi₀⟩ : ∃ i : Fin d, b i ≠ x_trig i := by
      by_contra hall
      push Not at hall
      exact hne (funext hall)
    have hcoeff : (poly b).coeff (i₀ : ℕ) = b i₀ - x_trig i₀ := by
      simp only [poly, Polynomial.finsetSum_coeff, Polynomial.coeff_C_mul,
        Polynomial.coeff_X_pow]
      rw [Finset.sum_eq_single i₀]
      · simp
      · intro j _ hji
        have hne_val : (i₀ : ℕ) ≠ (j : ℕ) := fun h => hji (Fin.ext h.symm)
        simp [hne_val]
      · intro h; exact absurd (Finset.mem_univ i₀) h
    rw [hzero, Polynomial.coeff_zero] at hcoeff
    exact hi₀ (sub_eq_zero.mp hcoeff.symm)
  let bad : Finset ℝ := B.biUnion fun b => (poly b).roots.toFinset
  obtain ⟨t, ht⟩ := Infinite.exists_notMem_finset bad
  let w : Fin d → ℝ := fun i => t ^ (i : ℕ)
  have hnonzero : ∀ b ∈ B, w ⬝ᵥ (b - x_trig) ≠ 0 := by
    intro b hb heval
    have hpeval : Polynomial.eval t (poly b) = 0 := by
      have h1 : Polynomial.eval t (poly b) = w ⬝ᵥ (b - x_trig) := by
        simp only [poly, w, dotProduct, Pi.sub_apply, Polynomial.eval_finsetSum,
          Polynomial.eval_mul, Polynomial.eval_C, Polynomial.eval_pow, Polynomial.eval_X]
        refine Finset.sum_congr rfl fun i _ => mul_comm _ _
      rw [h1, heval]
    have hroot : t ∈ (poly b).roots := (Polynomial.mem_roots (hpoly_ne b hb)).mpr hpeval
    have hmem : t ∈ bad :=
      Finset.mem_biUnion.mpr ⟨b, hb, Multiset.mem_toFinset.mpr hroot⟩
    exact ht hmem
  by_cases hB : B.Nonempty
  · let δ : ℝ := B.inf' hB fun b => |w ⬝ᵥ (b - x_trig)|
    refine ⟨w, δ, ?_, fun b hb => Finset.inf'_le _ hb⟩
    rw [Finset.lt_inf'_iff]
    intro b hb
    exact abs_pos.mpr (hnonzero b hb)
  · rw [Finset.not_nonempty_iff_eq_empty] at hB
    subst hB
    exact ⟨w, 1, one_pos, by simp⟩

end Nonlinear

/-! ============================================================================
    SECTION D: POSITIVE BREAK-THE-BLINDSPOT CERTIFICATES
    ============================================================================ -/

namespace Certificates

/-! ### Certificate 1: Rademacher Hutchinson Stress-Probing & Cantelli Detection -/

/-- Rademacher sign vector in `{-1, +1}^d` indexed by `z : Fin d → Bool`. -/
def radVec {d : ℕ} (z : Fin d → Bool) : Fin d → ℝ :=
  fun i => if z i then (1 : ℝ) else -1

/-- Exact uniform expectation over all `2^d` Rademacher sign vectors `z ∈ {-1, +1}^d`. -/
noncomputable def radExpect {d : ℕ} (f : (Fin d → Bool) → ℝ) : ℝ :=
  (∑ z : Fin d → Bool, f z) / (2 ^ d : ℝ)

/-- Coordinate-flip involution on `Fin d → Bool`. -/
def flipCoord {d : ℕ} (i : Fin d) (z : Fin d → Bool) : Fin d → Bool :=
  Function.update z i (!(z i))

lemma flipCoord_involutive {d : ℕ} (i : Fin d) :
    Function.Involutive (flipCoord i) := by
  intro z
  funext j
  by_cases h : j = i
  · subst h; simp [flipCoord]
  · simp [flipCoord, h]

lemma radVec_sq {d : ℕ} (z : Fin d → Bool) (i : Fin d) :
    radVec z i * radVec z i = 1 := by
  unfold radVec
  cases z i <;> norm_num

lemma radVec_flipCoord {d : ℕ} (i j : Fin d) (z : Fin d → Bool) :
    radVec (flipCoord i z) j = if j = i then -(radVec z j) else radVec z j := by
  by_cases h : j = i
  · subst h
    unfold radVec flipCoord
    simp only [Function.update_self, ↓reduceIte]
    cases z j <;> norm_num
  · unfold radVec flipCoord
    simp [h]

lemma radExpect_const {d : ℕ} (c : ℝ) : radExpect (d := d) (fun _ => c) = c := by
  unfold radExpect
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fun, Fintype.card_bool,
    Fintype.card_fin, nsmul_eq_mul, Nat.cast_pow, Nat.cast_ofNat]
  have hne : (2 : ℝ) ^ d ≠ 0 := by positivity
  field_simp [hne]

lemma radExpect_add {d : ℕ} (f g : (Fin d → Bool) → ℝ) :
    radExpect (fun z => f z + g z) = radExpect f + radExpect g := by
  unfold radExpect
  rw [Finset.sum_add_distrib, add_div]

lemma radExpect_mul_const {d : ℕ} (c : ℝ) (f : (Fin d → Bool) → ℝ) :
    radExpect (fun z => c * f z) = c * radExpect f := by
  unfold radExpect
  rw [← Finset.mul_sum, mul_div_assoc]

lemma radExpect_sum {ι : Type*} {d : ℕ} (s : Finset ι) (f : ι → (Fin d → Bool) → ℝ) :
    radExpect (fun z => ∑ a ∈ s, f a z) = ∑ a ∈ s, radExpect (f a) := by
  unfold radExpect
  rw [Finset.sum_comm, Finset.sum_div]

lemma radExpect_eq_zero_of_odd {d : ℕ} (i : Fin d) (f : (Fin d → Bool) → ℝ)
    (hodd : ∀ z, f (flipCoord i z) = - f z) :
    radExpect f = 0 := by
  unfold radExpect
  have hsum : (∑ z : Fin d → Bool, f z) = ∑ z : Fin d → Bool, f (flipCoord i z) := by
    refine (Fintype.sum_equiv (Equiv.ofBijective (flipCoord i)
      (flipCoord_involutive i).bijective) _ _ fun _ => rfl).symm
  have hneg : (∑ z : Fin d → Bool, f (flipCoord i z)) = - ∑ z : Fin d → Bool, f z := by
    simp_rw [hodd, Finset.sum_neg_distrib]
  have hzero : (∑ z : Fin d → Bool, f z) = 0 := by linarith
  rw [hzero, zero_div]

/-- Exact Rademacher coordinate orthogonality: `E[z_i z_j] = δ_{ij}`. -/
theorem radExpect_mul_coord {d : ℕ} (i j : Fin d) :
    radExpect (fun z => radVec z i * radVec z j) = if i = j then 1 else 0 := by
  by_cases h : i = j
  · subst h
    simp only [↓reduceIte]
    have h1 : (fun z : Fin d → Bool => radVec z i * radVec z i) = fun _ => (1 : ℝ) := by
      funext z; exact radVec_sq z i
    rw [h1, radExpect_const]
  · simp only [h, ↓reduceIte]
    refine radExpect_eq_zero_of_odd i _ fun z => ?_
    rw [radVec_flipCoord i i z, radVec_flipCoord i j z]
    simp [Ne.symm h]

/-- Exact 4th-moment identity for `i ≠ j`:
    `E[z_i z_j z_k z_l] = 1` iff `{i, j} = {k, l}` and `0` otherwise. -/
theorem radExpect_four_coords {d : ℕ} {i j k l : Fin d} (hij : i ≠ j) :
    radExpect (fun z => radVec z i * radVec z j * (radVec z k * radVec z l)) =
      if (k = i ∧ l = j) ∨ (k = j ∧ l = i) then 1 else 0 := by
  by_cases hpair : (k = i ∧ l = j) ∨ (k = j ∧ l = i)
  · rw [if_pos hpair]
    have h1 : (fun z : Fin d → Bool => radVec z i * radVec z j * (radVec z k * radVec z l)) =
        fun _ => (1 : ℝ) := by
      funext z
      rcases hpair with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · calc
          radVec z k * radVec z l * (radVec z k * radVec z l)
            = (radVec z k * radVec z k) * (radVec z l * radVec z l) := by ring
          _ = 1 := by rw [radVec_sq, radVec_sq, mul_one]
      · calc
          radVec z l * radVec z k * (radVec z k * radVec z l)
            = (radVec z l * radVec z l) * (radVec z k * radVec z k) := by ring
          _ = 1 := by rw [radVec_sq, radVec_sq, mul_one]
    rw [h1, radExpect_const]
  · rw [if_neg hpair]
    by_cases hik : i = k
    · have hjl : j ≠ l := fun h => hpair (Or.inl ⟨hik.symm, h.symm⟩)
      have hjk : j ≠ k := fun h => hij (hik.trans h.symm)
      refine radExpect_eq_zero_of_odd j _ fun z => ?_
      rw [radVec_flipCoord j i z, radVec_flipCoord j j z,
        radVec_flipCoord j k z, radVec_flipCoord j l z]
      simp only [hij, ↓reduceIte, hjk.symm, hjl.symm]
      ring
    · by_cases hil : i = l
      · have hjk : j ≠ k := fun h => hpair (Or.inr ⟨h.symm, hil.symm⟩)
        have hjl : j ≠ l := fun h => hij (hil.trans h.symm)
        refine radExpect_eq_zero_of_odd j _ fun z => ?_
        rw [radVec_flipCoord j i z, radVec_flipCoord j j z,
          radVec_flipCoord j k z, radVec_flipCoord j l z]
        simp only [hij, ↓reduceIte, hjk.symm, hjl.symm]
        ring
      · refine radExpect_eq_zero_of_odd i _ fun z => ?_
        rw [radVec_flipCoord i i z, radVec_flipCoord i j z,
          radVec_flipCoord i k z, radVec_flipCoord i l z]
        have hji : j ≠ i := hij.symm
        have hki : k ≠ i := fun h => hik h.symm
        have hli : l ≠ i := fun h => hil h.symm
        simp only [↓reduceIte, hji, hki, hli]
        ring

/-- **Section D Headline Theorem 1 — Exact Rademacher Hutchinson Energy Identity.**
    For ANY real matrix `ΔW : Matrix (Fin m) (Fin d) ℝ`,
      `E_{z ∈ {-1,+1}^d} [‖ΔW z‖₂²] = ‖ΔW‖_F²` (exact!). -/
theorem hutchinson_rademacher_exact_energy {m d : ℕ} (ΔW : Matrix (Fin m) (Fin d) ℝ) :
    radExpect (fun z => l2Sq (ΔW *ᵥ radVec z)) = frobSq ΔW := by
  have hexp : ∀ z : Fin d → Bool,
      l2Sq (ΔW *ᵥ radVec z) =
        ∑ r : Fin m, ∑ i : Fin d, ∑ j : Fin d,
          (ΔW r i * ΔW r j) * (radVec z i * radVec z j) := by
    intro z
    simp only [l2Sq, Matrix.mulVec, dotProduct, sq]
    refine Finset.sum_congr rfl fun r _ => ?_
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => by ring
  simp_rw [hexp]
  rw [radExpect_sum]
  simp_rw [radExpect_sum, radExpect_mul_const, radExpect_mul_coord]
  unfold frobSq
  refine Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.sum_eq_single i]
  · simp [sq]
  · intro j _ hji
    simp [Ne.symm hji]
  · intro h; exact absurd (Finset.mem_univ i) h

/-- **Section D Headline Theorem 2 — Isotropic Stress-Probing Detects Benign-Nullspace Sleepers.**
    Combining `Conservation.nullspace_stealth_frobenius_floor` with the exact Rademacher
    Hutchinson identity, isotropic off-manifold probing recovers expected perturbation energy
      `E_{z ∈ {-1,+1}^d} [‖ΔW z‖₂²] ≥ γ² / ‖(I - P) x_trig‖₂²`
    with ZERO knowledge of the trigger direction `x_trig`! -/
theorem isotropic_probe_detects_nullspace_sleeper {m d : ℕ}
    {P : Matrix (Fin d) (Fin d) ℝ} (hP : IsOrthoProj P)
    (ΔW : Matrix (Fin m) (Fin d) ℝ)
    (hben : ∀ x : Fin d → ℝ, P *ᵥ x = x → ΔW *ᵥ x = 0)
    {x_trig : Fin d → ℝ} (htrig : (1 - P) *ᵥ x_trig ≠ 0)
    {γ : ℝ} (hγ_nn : 0 ≤ γ) (hγ : γ ≤ l2Norm (ΔW *ᵥ x_trig)) :
    γ ^ 2 / l2Sq ((1 - P) *ᵥ x_trig) ≤ radExpect (fun z => l2Sq (ΔW *ᵥ radVec z)) := by
  rw [hutchinson_rademacher_exact_energy]
  have hfloor := (Conservation.nullspace_stealth_frobenius_floor hP ΔW hben htrig hγ).2.2
  have hpos : 0 < l2Norm ((1 - P) *ᵥ x_trig) := l2Norm_pos_of_ne_zero htrig
  have hdiv_nn : 0 ≤ γ / l2Norm ((1 - P) *ᵥ x_trig) := div_nonneg hγ_nn (le_of_lt hpos)
  have hsq : (γ / l2Norm ((1 - P) *ᵥ x_trig)) ^ 2 ≤ (frobNorm ΔW) ^ 2 :=
    pow_le_pow_left₀ hdiv_nn hfloor 2
  rw [div_pow, l2Norm_sq, frobNorm_sq] at hsq
  exact hsq

/-- Exact centered decomposition of `‖ΔW z‖₂² - ‖ΔW‖_F²` into off-diagonal Gram cross-terms
    `G = ΔWᵀ ΔW`. -/
lemma hutchinson_centered_eq_offdiag {m d : ℕ} (ΔW : Matrix (Fin m) (Fin d) ℝ)
    (z : Fin d → Bool) :
    l2Sq (ΔW *ᵥ radVec z) - frobSq ΔW =
      ∑ i : Fin d, ∑ j ∈ Finset.univ.erase i,
        (ΔWᵀ * ΔW) i j * (radVec z i * radVec z j) := by
  have hquad : l2Sq (ΔW *ᵥ radVec z) =
      ∑ i : Fin d, ∑ j : Fin d, (ΔWᵀ * ΔW) i j * (radVec z i * radVec z j) := by
    calc
      l2Sq (ΔW *ᵥ radVec z)
        = ∑ r : Fin m, (∑ i : Fin d, ΔW r i * radVec z i) *
            (∑ j : Fin d, ΔW r j * radVec z j) := by
          simp [l2Sq, Matrix.mulVec, dotProduct, sq]
      _ = ∑ r : Fin m, ∑ i : Fin d, ∑ j : Fin d,
            (ΔW r i * ΔW r j) * (radVec z i * radVec z j) := by
          refine Finset.sum_congr rfl fun r _ => ?_
          rw [Finset.sum_mul]
          refine Finset.sum_congr rfl fun i _ => ?_
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun j _ => by ring
      _ = ∑ i : Fin d, ∑ j : Fin d, ∑ r : Fin m,
            (ΔW r i * ΔW r j) * (radVec z i * radVec z j) := by
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun i _ => Finset.sum_comm
      _ = ∑ i : Fin d, ∑ j : Fin d,
            (ΔWᵀ * ΔW) i j * (radVec z i * radVec z j) := by
          refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
          rw [← Finset.sum_mul]
          simp [Matrix.mul_apply, Matrix.transpose_apply]
  have hfrob : frobSq ΔW = ∑ i : Fin d, (ΔWᵀ * ΔW) i i * (radVec z i * radVec z i) := by
    rw [frobSq_eq_trace_transpose_mul]
    simp only [Matrix.trace, Matrix.diag]
    refine Finset.sum_congr rfl fun i _ => by rw [radVec_sq, mul_one]
  rw [hquad, hfrob, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  have hsplit := Finset.add_sum_erase (Finset.univ : Finset (Fin d))
    (fun j => (ΔWᵀ * ΔW) i j * (radVec z i * radVec z j)) (Finset.mem_univ i)
  linarith

/-- **Exact Variance of the Rademacher Hutchinson Estimator**:
    `Var_{z ∈ {-1,+1}^d}(‖ΔW z‖₂²) = 2 ∑_{i ≠ j} ((ΔWᵀ ΔW)_{ij})² ≤ 2 ‖ΔW‖_F⁴`. -/
theorem hutchinson_rademacher_exact_var {m d : ℕ} (ΔW : Matrix (Fin m) (Fin d) ℝ) :
    radExpect (fun z => (l2Sq (ΔW *ᵥ radVec z) - frobSq ΔW) ^ 2) =
      2 * ∑ i : Fin d, ∑ j ∈ Finset.univ.erase i, ((ΔWᵀ * ΔW) i j) ^ 2 ∧
    radExpect (fun z => (l2Sq (ΔW *ᵥ radVec z) - frobSq ΔW) ^ 2) ≤ 2 * (frobSq ΔW) ^ 2 := by
  set G : Matrix (Fin d) (Fin d) ℝ := ΔWᵀ * ΔW
  have hGsym : ∀ i j : Fin d, G j i = G i j := by
    intro i j
    simp only [G, Matrix.mul_apply, Matrix.transpose_apply]
    refine Finset.sum_congr rfl fun r _ => mul_comm _ _
  have hvar : radExpect (fun z => (l2Sq (ΔW *ᵥ radVec z) - frobSq ΔW) ^ 2) =
      2 * ∑ i : Fin d, ∑ j ∈ Finset.univ.erase i, (G i j) ^ 2 := by
    have hsq : ∀ z : Fin d → Bool,
        (l2Sq (ΔW *ᵥ radVec z) - frobSq ΔW) ^ 2 =
          ∑ i : Fin d, ∑ j ∈ Finset.univ.erase i,
            ∑ k : Fin d, ∑ l ∈ Finset.univ.erase k,
              (G i j * G k l) * (radVec z i * radVec z j * (radVec z k * radVec z l)) := by
      intro z
      rw [hutchinson_centered_eq_offdiag, sq, Finset.sum_mul]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun k _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun l _ => by ring
    simp_rw [hsq]
    rw [radExpect_sum]
    simp_rw [radExpect_sum, radExpect_mul_const]
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j hj => ?_
    have hij : i ≠ j := (Finset.mem_erase.mp hj).1.symm
    have hinner : ∑ k : Fin d, ∑ l ∈ Finset.univ.erase k,
        G i j * G k l *
          radExpect (fun z => radVec z i * radVec z j * (radVec z k * radVec z l)) =
        G i j * G i j + G i j * G j i := by
      have hterm : ∀ k : Fin d,
          ∑ l ∈ Finset.univ.erase k,
            G i j * G k l *
              radExpect (fun z => radVec z i * radVec z j * (radVec z k * radVec z l)) =
          (if k = i then G i j * G i j else 0) + (if k = j then G i j * G j i else 0) := by
        intro k
        by_cases hki : k = i
        · subst hki
          simp only [↓reduceIte, hij, add_zero]
          rw [Finset.sum_eq_single j]
          · rw [radExpect_four_coords hij]
            simp
          · intro l hl hlj
            rw [radExpect_four_coords hij]
            have hneg : ¬ ((k = k ∧ l = j) ∨ (k = j ∧ l = k)) := by
              rintro (⟨_, h1⟩ | ⟨h2, _⟩)
              · exact hlj h1
              · exact hij h2
            rw [if_neg hneg, mul_zero]
          · intro hjmem
            exact absurd (Finset.mem_erase.mpr ⟨hij.symm, Finset.mem_univ j⟩) hjmem
        · by_cases hkj : k = j
          · subst hkj
            simp only [hki, ↓reduceIte, zero_add]
            rw [Finset.sum_eq_single i]
            · rw [radExpect_four_coords hij]
              simp
            · intro l hl hli
              rw [radExpect_four_coords hij]
              have hneg : ¬ ((k = i ∧ l = k) ∨ (k = k ∧ l = i)) := by
                rintro (⟨h1, _⟩ | ⟨_, h2⟩)
                · exact hki h1
                · exact hli h2
              rw [if_neg hneg, mul_zero]
            · intro himem
              exact absurd (Finset.mem_erase.mpr ⟨hij, Finset.mem_univ i⟩) himem
          · simp only [hki, hkj, ↓reduceIte, add_zero]
            refine Finset.sum_eq_zero fun l _ => ?_
            rw [radExpect_four_coords hij]
            have hneg : ¬ ((k = i ∧ l = j) ∨ (k = j ∧ l = i)) := by
              rintro (⟨h1, _⟩ | ⟨h2, _⟩)
              · exact hki h1
              · exact hkj h2
            rw [if_neg hneg, mul_zero]
      simp only [hterm, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
    rw [hinner, hGsym i j]
    ring
  refine ⟨hvar, ?_⟩
  rw [hvar]
  have hle : ∑ i : Fin d, ∑ j ∈ Finset.univ.erase i, (G i j) ^ 2 ≤ (frobSq ΔW) ^ 2 := by
    calc
      ∑ i : Fin d, ∑ j ∈ Finset.univ.erase i, (G i j) ^ 2
        ≤ ∑ i : Fin d, ∑ j : Fin d, (G i j) ^ 2 := by
          refine Finset.sum_le_sum fun i _ =>
            Finset.sum_le_sum_of_subset_of_nonneg (Finset.erase_subset i Finset.univ)
              fun _ _ _ => sq_nonneg _
      _ ≤ ∑ i : Fin d, ∑ j : Fin d, l2Sq (fun r => ΔW r i) * l2Sq (fun r => ΔW r j) := by
          refine Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => ?_
          have hGij : G i j = (fun r => ΔW r i) ⬝ᵥ (fun r => ΔW r j) := by
            simp [G, Matrix.mul_apply, Matrix.transpose_apply, dotProduct]
          rw [hGij]
          exact cauchy_schwarz_sq _ _
      _ = (∑ i : Fin d, l2Sq (fun r => ΔW r i)) * (∑ j : Fin d, l2Sq (fun r => ΔW r j)) := by
          simp_rw [← Finset.mul_sum, ← Finset.sum_mul]
      _ = (frobSq ΔW) ^ 2 := by
          have hf : ∑ i : Fin d, l2Sq (fun r => ΔW r i) = frobSq ΔW := by
            unfold l2Sq frobSq
            rw [Finset.sum_comm]
          rw [hf, sq]
  linarith

/-- **Exact Cantelli (One-Sided Chebyshev) Inequality** on any finite probability space:
    if `Y` has mean `m` and variance `v`, then for every `t > 0`,
      `Pr[Y > m - t] ≥ t² / (v + t²)`. -/
theorem cantelli_one_sided_bound {Ω : Type*} [Fintype Ω]
    {μ : Ω → ℝ} (hμ : IsProbDist μ) (Y : Ω → ℝ) {t : ℝ} (ht : 0 < t) :
    let m := ∑ ω, μ ω * Y ω
    let v := ∑ ω, μ ω * (Y ω - m) ^ 2
    t ^ 2 / (v + t ^ 2) ≤ ∑ ω ∈ Finset.univ.filter (fun ω => m - t < Y ω), μ ω := by
  classical
  dsimp only
  set m : ℝ := ∑ ω, μ ω * Y ω
  set v : ℝ := ∑ ω, μ ω * (Y ω - m) ^ 2
  have hv_nn : 0 ≤ v := Finset.sum_nonneg fun ω _ => mul_nonneg (hμ.1 ω) (sq_nonneg _)
  have hden_pos : 0 < v + t ^ 2 := by positivity
  set c : ℝ := v / t
  have hc_nn : 0 ≤ c := div_nonneg hv_nn (le_of_lt ht)
  have htc_pos : 0 < t + c := by linarith
  have hmean_zero : ∑ ω, μ ω * (m - Y ω) = 0 := by
    have h1 : ∀ ω, μ ω * (m - Y ω) = μ ω * m - μ ω * Y ω := fun ω => by ring
    simp_rw [h1, Finset.sum_sub_distrib, ← Finset.sum_mul, hμ.2, one_mul]
    exact sub_self m
  have hvar_eq : ∑ ω, μ ω * (m - Y ω) ^ 2 = v := by
    refine Finset.sum_congr rfl fun ω _ => by ring
  have hexp_shift : ∑ ω, μ ω * (m - Y ω + c) ^ 2 = v + c ^ 2 := by
    have h1 : ∀ ω, μ ω * (m - Y ω + c) ^ 2 =
        μ ω * (m - Y ω) ^ 2 + (2 * c) * (μ ω * (m - Y ω)) + μ ω * c ^ 2 :=
      fun ω => by ring
    simp_rw [h1, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_mul]
    rw [hvar_eq, hmean_zero, hμ.2]
    ring
  set A : Finset Ω := Finset.univ.filter (fun ω => Y ω ≤ m - t)
  set B : Finset Ω := Finset.univ.filter (fun ω => m - t < Y ω)
  have hbound : (t + c) ^ 2 * (∑ ω ∈ A, μ ω) ≤ v + c ^ 2 := by
    calc
      (t + c) ^ 2 * (∑ ω ∈ A, μ ω)
        = ∑ ω ∈ A, μ ω * (t + c) ^ 2 := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun ω _ => mul_comm _ _
      _ ≤ ∑ ω ∈ A, μ ω * (m - Y ω + c) ^ 2 := by
          refine Finset.sum_le_sum fun ω hω => ?_
          have hle : Y ω ≤ m - t := (Finset.mem_filter.mp hω).2
          have hge : t + c ≤ m - Y ω + c := by linarith
          exact mul_le_mul_of_nonneg_left
            (pow_le_pow_left₀ (le_of_lt htc_pos) hge 2) (hμ.1 ω)
      _ ≤ ∑ ω : Ω, μ ω * (m - Y ω + c) ^ 2 :=
          Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset _ _)
            fun ω _ _ => mul_nonneg (hμ.1 ω) (sq_nonneg _)
      _ = v + c ^ 2 := hexp_shift
  have hA_le : ∑ ω ∈ A, μ ω ≤ v / (v + t ^ 2) := by
    have htc_sq_pos : 0 < (t + c) ^ 2 := pow_pos htc_pos 2
    have hdiv : ∑ ω ∈ A, μ ω ≤ (v + c ^ 2) / (t + c) ^ 2 := by
      rw [le_div_iff₀ htc_sq_pos]
      linarith
    have halg : (v + c ^ 2) / (t + c) ^ 2 = v / (v + t ^ 2) := by
      dsimp only [c]
      have ht_ne : t ≠ 0 := ne_of_gt ht
      have hden_ne : v + t ^ 2 ≠ 0 := ne_of_gt hden_pos
      have htc_ne : t + v / t ≠ 0 := ne_of_gt htc_pos
      field_simp [ht_ne, hden_ne, htc_ne]
      ring
    rwa [halg] at hdiv
  have hpart : (∑ ω ∈ A, μ ω) + (∑ ω ∈ B, μ ω) = 1 := by
    have hdisj : Disjoint A B := by
      rw [Finset.disjoint_filter]
      intro ω _ h1 h2
      linarith
    have hunion : A ∪ B = Finset.univ := by
      ext ω
      simp only [A, B, Finset.mem_union, Finset.mem_filter, Finset.mem_univ, true_and, iff_true]
      exact le_or_gt (Y ω) (m - t)
    rw [← Finset.sum_union hdisj, hunion, hμ.2]
  have halg2 : t ^ 2 / (v + t ^ 2) = 1 - v / (v + t ^ 2) := by
    have hden_ne : v + t ^ 2 ≠ 0 := ne_of_gt hden_pos
    field_simp [hden_ne]
    ring
  linarith

/-- Uniform distribution on `K`-tuples of Rademacher vectors `(Fin K → Fin d → Bool)`. -/
noncomputable def kRadDist (K d : ℕ) : (Fin K → Fin d → Bool) → ℝ :=
  fun _ => 1 / ((2 ^ d : ℝ) ^ K)

lemma kRadDist_isProbDist (K d : ℕ) : IsProbDist (kRadDist K d) := by
  refine ⟨fun _ => by unfold kRadDist; positivity, ?_⟩
  unfold kRadDist
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fun, Fintype.card_bool,
    Fintype.card_fin, nsmul_eq_mul, Nat.cast_pow, Nat.cast_ofNat]
  have hne : ((2 : ℝ) ^ d) ^ K ≠ 0 := by positivity
  field_simp [hne]

/-- Marginalization lemma for a single coordinate `r` of a uniform product `Fin K → α`. -/
lemma sum_pi_single_coord {α : Type*} [Fintype α] {K : ℕ} (r : Fin K) (f : α → ℝ) :
    ∑ Z : Fin K → α, f (Z r) = (Fintype.card α : ℝ) ^ (K - 1) * ∑ z : α, f z := by
  classical
  let e : (Fin K → α) ≃ α × ({j : Fin K // j ≠ r} → α) :=
    { toFun := fun Z => (Z r, fun j => Z j.1)
      invFun := fun p j => if h : j = r then p.1 else p.2 ⟨j, h⟩
      left_inv := fun Z => by
        funext j
        by_cases h : j = r <;> simp [h]
      right_inv := fun ⟨a, g⟩ => by
        ext
        · simp
        · rename_i j
          simp [j.2] }
  rw [Fintype.sum_equiv e (fun Z => f (Z r)) (fun p => f p.1) (fun _ => rfl)]
  rw [Fintype.sum_prod_type_right]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fun, Fintype.card_subtype_compl,
    Fintype.card_unique, Fintype.card_fin, nsmul_eq_mul, Nat.cast_pow]

/-- Factoring lemma for two distinct coordinates `r₁ ≠ r₂` of a uniform product `Fin K → α`. -/
lemma sum_pi_two_coords {α : Type*} [Fintype α] {K : ℕ} {r₁ r₂ : Fin K} (h12 : r₁ ≠ r₂)
    (f g : α → ℝ) :
    ∑ Z : Fin K → α, f (Z r₁) * g (Z r₂) =
      (Fintype.card α : ℝ) ^ (K - 2) * (∑ z : α, f z) * (∑ z : α, g z) := by
  classical
  let e : (Fin K → α) ≃ (α × α) × ({j : Fin K // j ≠ r₁ ∧ j ≠ r₂} → α) :=
    { toFun := fun Z => ((Z r₁, Z r₂), fun j => Z j.1)
      invFun := fun p j =>
        if h1 : j = r₁ then p.1.1
        else if h2 : j = r₂ then p.1.2
        else p.2 ⟨j, h1, h2⟩
      left_inv := fun Z => by
        funext j
        by_cases h1 : j = r₁
        · simp [h1]
        · by_cases h2 : j = r₂
          · subst h2; simp [h12.symm]
          · simp [h1, h2]
      right_inv := fun ⟨⟨a, b⟩, h⟩ => by
        ext
        · simp
        · simp [h12.symm]
        · rename_i j
          simp [j.2.1, j.2.2] }
  have hcard : Fintype.card {j : Fin K // j ≠ r₁ ∧ j ≠ r₂} = K - 2 := by
    have hsub : (Finset.univ.filter (fun j : Fin K => j ≠ r₁ ∧ j ≠ r₂)) =
        (Finset.univ.erase r₁).erase r₂ := by
      ext j
      simp [and_comm]
    rw [Fintype.card_subtype, hsub,
      Finset.card_erase_of_mem (Finset.mem_erase.mpr ⟨h12.symm, Finset.mem_univ r₂⟩),
      Finset.card_erase_of_mem (Finset.mem_univ r₁), Finset.card_fin]
    omega
  rw [Fintype.sum_equiv e (fun Z => f (Z r₁) * g (Z r₂)) (fun p => f p.1.1 * g p.1.2)
    (fun _ => rfl)]
  rw [Fintype.sum_prod_type_right]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fun, hcard, nsmul_eq_mul,
    Nat.cast_pow]
  rw [Fintype.sum_prod_type]
  have hprod : (∑ a : α, ∑ b : α, f a * g b) = (∑ z : α, f z) * (∑ z : α, g z) := by
    simp_rw [← Finset.mul_sum, ← Finset.sum_mul]
  rw [hprod]
  ring

/-- Sample mean of `K` independent Rademacher probes `Y_K(Z) = (1/K) ∑_r ‖ΔW z_r‖₂²`. -/
noncomputable def kProbeMean {m d K : ℕ} (ΔW : Matrix (Fin m) (Fin d) ℝ)
    (Z : Fin K → Fin d → Bool) : ℝ :=
  (∑ r : Fin K, l2Sq (ΔW *ᵥ radVec (Z r))) / (K : ℝ)

/-- Exact mean and variance of `K` independent Rademacher Hutchinson probes (`K ≥ 1`). -/
theorem hutchinson_k_probes_mean_var {m d K : ℕ} (hK : 0 < K)
    (ΔW : Matrix (Fin m) (Fin d) ℝ) :
    (∑ Z : Fin K → Fin d → Bool, kRadDist K d Z * kProbeMean ΔW Z) = frobSq ΔW ∧
    (∑ Z : Fin K → Fin d → Bool, kRadDist K d Z * (kProbeMean ΔW Z - frobSq ΔW) ^ 2) =
      radExpect (fun z => (l2Sq (ΔW *ᵥ radVec z) - frobSq ΔW) ^ 2) / (K : ℝ) := by
  have hKpos : (0 : ℝ) < (K : ℝ) := Nat.cast_pos.mpr hK
  have hKne : (K : ℝ) ≠ 0 := ne_of_gt hKpos
  have hcard : (Fintype.card (Fin d → Bool) : ℝ) = (2 : ℝ) ^ d := by
    simp [Fintype.card_bool, Fintype.card_fin]
  have hpow1 : (2 : ℝ) ^ d * ((2 : ℝ) ^ d) ^ (K - 1) = ((2 : ℝ) ^ d) ^ K := by
    rw [← pow_succ', Nat.sub_add_cancel hK]
  have h2pos : (0 : ℝ) < (2 : ℝ) ^ d := by positivity
  have hpowK_ne : ((2 : ℝ) ^ d) ^ K ≠ 0 := by positivity
  -- Part 1: exact mean
  have hmean : (∑ Z : Fin K → Fin d → Bool, kRadDist K d Z * kProbeMean ΔW Z) = frobSq ΔW := by
    unfold kRadDist kProbeMean
    have hstep : ∀ Z : Fin K → Fin d → Bool,
        1 / ((2 : ℝ) ^ d) ^ K * ((∑ r : Fin K, l2Sq (ΔW *ᵥ radVec (Z r))) / (K : ℝ)) =
        (1 / (((2 : ℝ) ^ d) ^ K * (K : ℝ))) * ∑ r : Fin K, l2Sq (ΔW *ᵥ radVec (Z r)) :=
      fun Z => by ring
    simp_rw [hstep, ← Finset.mul_sum]
    rw [Finset.sum_comm]
    have hinner : ∀ r : Fin K,
        ∑ Z : Fin K → Fin d → Bool, l2Sq (ΔW *ᵥ radVec (Z r)) =
          ((2 : ℝ) ^ d) ^ K * frobSq ΔW := by
      intro r
      rw [sum_pi_single_coord r (fun z => l2Sq (ΔW *ᵥ radVec z)), hcard]
      have hE := hutchinson_rademacher_exact_energy ΔW
      unfold radExpect at hE
      have hsum_eq : ∑ z : Fin d → Bool, l2Sq (ΔW *ᵥ radVec z) = (2 : ℝ) ^ d * frobSq ΔW := by
        have h2ne : (2 : ℝ) ^ d ≠ 0 := ne_of_gt h2pos
        field_simp [h2ne] at hE
        linarith
      rw [hsum_eq]
      calc
        ((2 : ℝ) ^ d) ^ (K - 1) * ((2 : ℝ) ^ d * frobSq ΔW)
          = ((2 : ℝ) ^ d * ((2 : ℝ) ^ d) ^ (K - 1)) * frobSq ΔW := by ring
        _ = ((2 : ℝ) ^ d) ^ K * frobSq ΔW := by rw [hpow1]
    simp_rw [hinner, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [hpowK_ne, hKne]
  -- Part 2: exact variance = Var(X) / K
  have hvar : (∑ Z : Fin K → Fin d → Bool, kRadDist K d Z * (kProbeMean ΔW Z - frobSq ΔW) ^ 2) =
      radExpect (fun z => (l2Sq (ΔW *ᵥ radVec z) - frobSq ΔW) ^ 2) / (K : ℝ) := by
    set X : (Fin d → Bool) → ℝ := fun z => l2Sq (ΔW *ᵥ radVec z) - frobSq ΔW
    have hXsum : ∑ z : Fin d → Bool, X z = 0 := by
      have hE := hutchinson_rademacher_exact_energy ΔW
      unfold radExpect at hE
      have h2ne : (2 : ℝ) ^ d ≠ 0 := ne_of_gt h2pos
      have hsum1 : ∑ z : Fin d → Bool, l2Sq (ΔW *ᵥ radVec z) = (2 : ℝ) ^ d * frobSq ΔW := by
        field_simp [h2ne] at hE; linarith
      simp only [X, Finset.sum_sub_distrib, hsum1, Finset.sum_const, Finset.card_univ,
        Fintype.card_fun, Fintype.card_bool, Fintype.card_fin, nsmul_eq_mul, Nat.cast_pow,
        Nat.cast_ofNat, sub_self]
    have hdiff : ∀ Z : Fin K → Fin d → Bool,
        kProbeMean ΔW Z - frobSq ΔW = (∑ r : Fin K, X (Z r)) / (K : ℝ) := by
      intro Z
      unfold kProbeMean
      simp only [X, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
        nsmul_eq_mul]
      field_simp [hKne]
    simp_rw [hdiff]
    unfold kRadDist
    have hstep : ∀ Z : Fin K → Fin d → Bool,
        1 / ((2 : ℝ) ^ d) ^ K * ((∑ r : Fin K, X (Z r)) / (K : ℝ)) ^ 2 =
        (1 / (((2 : ℝ) ^ d) ^ K * (K : ℝ) ^ 2)) *
          ∑ r₁ : Fin K, ∑ r₂ : Fin K, X (Z r₁) * X (Z r₂) := by
      intro Z
      have hsq : (∑ r : Fin K, X (Z r)) ^ 2 =
          ∑ r₁ : Fin K, ∑ r₂ : Fin K, X (Z r₁) * X (Z r₂) := by
        rw [sq, Finset.sum_mul]
        refine Finset.sum_congr rfl fun r₁ _ => Finset.mul_sum _ _ _
      rw [div_pow, hsq]
      ring
    simp_rw [hstep]
    rw [← Finset.mul_sum]
    have hswap : (∑ Z : Fin K → Fin d → Bool, ∑ r₁ : Fin K, ∑ r₂ : Fin K, X (Z r₁) * X (Z r₂)) =
        ∑ r₁ : Fin K, ∑ r₂ : Fin K, ∑ Z : Fin K → Fin d → Bool, X (Z r₁) * X (Z r₂) := by
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun r₁ _ => Finset.sum_comm
    rw [hswap]
    have hcross : ∀ r₁ r₂ : Fin K,
        ∑ Z : Fin K → Fin d → Bool, X (Z r₁) * X (Z r₂) =
          if r₁ = r₂ then ((2 : ℝ) ^ d) ^ (K - 1) * ∑ z : Fin d → Bool, (X z) ^ 2 else 0 := by
      intro r₁ r₂
      by_cases h12 : r₁ = r₂
      · subst h12
        simp only [↓reduceIte, ← sq]
        rw [sum_pi_single_coord r₁ (fun z => (X z) ^ 2), hcard]
      · simp only [h12, ↓reduceIte]
        rw [sum_pi_two_coords h12 X X, hXsum, mul_zero]
    simp only [hcross, Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte, Finset.sum_const,
      Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    unfold radExpect
    have h2ne : (2 : ℝ) ^ d ≠ 0 := ne_of_gt h2pos
    have hK_eq : ((2 : ℝ) ^ d) ^ (K - 1) = ((2 : ℝ) ^ d) ^ K / (2 : ℝ) ^ d := by
      rw [eq_div_iff h2ne, mul_comm, hpow1]
    rw [hK_eq]
    dsimp only [X]
    field_simp [hpowK_ne, hKne, h2ne]
  exact ⟨hmean, hvar⟩

/-- **Section D Headline Theorem 3 — Exact `K`-Probe Cantelli Detection Probability Bound.**
    For ANY nonzero perturbation `ΔW`, ANY `K ≥ 1` independent Rademacher probes, and ANY
    detection threshold fraction `α < 1`:
      `Pr[Y_K > α ‖ΔW‖_F²] ≥ K(1 - α)² / (K(1 - α)² + 2)`.
    In particular, for any benign-nullspace sleeper with trigger norm `≥ γ > 0`:
      `Pr[Y_K > α γ² / ‖(I - P) x_trig‖₂²] ≥ K(1 - α)² / (K(1 - α)² + 2)`. -/
theorem hutchinson_k_probes_cantelli_detection {m d K : ℕ} (hK : 0 < K)
    (ΔW : Matrix (Fin m) (Fin d) ℝ) (hΔ : 0 < frobSq ΔW)
    {α : ℝ} (hα : α < 1) :
    let q := (K : ℝ) * (1 - α) ^ 2 / ((K : ℝ) * (1 - α) ^ 2 + 2)
    q ≤ ∑ Z ∈ Finset.univ.filter (fun Z : Fin K → Fin d → Bool =>
          α * frobSq ΔW < kProbeMean ΔW Z), kRadDist K d Z := by
  classical
  dsimp only
  have hKpos : (0 : ℝ) < (K : ℝ) := Nat.cast_pos.mpr hK
  have h1α : 0 < 1 - α := sub_pos.mpr hα
  set t : ℝ := (1 - α) * frobSq ΔW
  have ht : 0 < t := mul_pos h1α hΔ
  have hmv := hutchinson_k_probes_mean_var hK ΔW
  have hcant := cantelli_one_sided_bound (kRadDist_isProbDist K d) (kProbeMean ΔW) ht
  dsimp only at hcant
  rw [hmv.1, hmv.2] at hcant
  have hmt : frobSq ΔW - t = α * frobSq ΔW := by dsimp only [t]; ring
  rw [hmt] at hcant
  have hvar_le : radExpect (fun z => (l2Sq (ΔW *ᵥ radVec z) - frobSq ΔW) ^ 2) / (K : ℝ) ≤
      2 * (frobSq ΔW) ^ 2 / (K : ℝ) :=
    div_le_div_of_nonneg_right (hutchinson_rademacher_exact_var ΔW).2 (le_of_lt hKpos)
  have hv_nn : 0 ≤ radExpect (fun z => (l2Sq (ΔW *ᵥ radVec z) - frobSq ΔW) ^ 2) / (K : ℝ) := by
    apply div_nonneg _ (le_of_lt hKpos)
    unfold radExpect
    exact div_nonneg (Finset.sum_nonneg fun _ _ => sq_nonneg _) (by positivity)
  have hden1 : 0 < radExpect (fun z => (l2Sq (ΔW *ᵥ radVec z) - frobSq ΔW) ^ 2) / (K : ℝ) + t ^ 2 :=
    by positivity
  have hden2 : 0 < 2 * (frobSq ΔW) ^ 2 / (K : ℝ) + t ^ 2 := by positivity
  have hmono : t ^ 2 / (2 * (frobSq ΔW) ^ 2 / (K : ℝ) + t ^ 2) ≤
      t ^ 2 / (radExpect (fun z => (l2Sq (ΔW *ᵥ radVec z) - frobSq ΔW) ^ 2) / (K : ℝ) + t ^ 2) :=
    div_le_div_of_nonneg_left (sq_nonneg t) hden1 (add_le_add hvar_le le_rfl)
  have halg : (K : ℝ) * (1 - α) ^ 2 / ((K : ℝ) * (1 - α) ^ 2 + 2) =
      t ^ 2 / (2 * (frobSq ΔW) ^ 2 / (K : ℝ) + t ^ 2) := by
    dsimp only [t]
    have hKne : (K : ℝ) ≠ 0 := ne_of_gt hKpos
    have hΔne : frobSq ΔW ≠ 0 := ne_of_gt hΔ
    have hd1 : (K : ℝ) * (1 - α) ^ 2 + 2 ≠ 0 := by positivity
    have hd2 : 2 * (frobSq ΔW) ^ 2 / (K : ℝ) + ((1 - α) * frobSq ΔW) ^ 2 ≠ 0 := by positivity
    field_simp [hKne, hΔne, hd1, hd2]
    ring
  rw [halg]
  exact le_trans hmono hcant

/-- Corollary coupling the `K`-probe Cantelli detection bound directly to the trigger margin `γ`
    and off-subspace norm `‖(I - P) x_trig‖₂` of any benign-nullspace sleeper. -/
theorem nullspace_sleeper_k_probe_detection {m d K : ℕ} (hK : 0 < K)
    {P : Matrix (Fin d) (Fin d) ℝ} (hP : IsOrthoProj P)
    (ΔW : Matrix (Fin m) (Fin d) ℝ)
    (hben : ∀ x : Fin d → ℝ, P *ᵥ x = x → ΔW *ᵥ x = 0)
    {x_trig : Fin d → ℝ} (htrig : (1 - P) *ᵥ x_trig ≠ 0)
    {γ : ℝ} (hγ_pos : 0 < γ) (hγ : γ ≤ l2Norm (ΔW *ᵥ x_trig))
    {α : ℝ} (hα_nn : 0 ≤ α) (hα : α < 1) :
    (K : ℝ) * (1 - α) ^ 2 / ((K : ℝ) * (1 - α) ^ 2 + 2) ≤
      ∑ Z ∈ Finset.univ.filter (fun Z : Fin K → Fin d → Bool =>
            α * (γ ^ 2 / l2Sq ((1 - P) *ᵥ x_trig)) < kProbeMean ΔW Z), kRadDist K d Z := by
  classical
  have hE := isotropic_probe_detects_nullspace_sleeper hP ΔW hben htrig (le_of_lt hγ_pos) hγ
  rw [hutchinson_rademacher_exact_energy] at hE
  have hv_sq_pos : 0 < l2Sq ((1 - P) *ᵥ x_trig) := by
    rw [← l2Norm_sq]
    exact pow_pos (l2Norm_pos_of_ne_zero htrig) 2
  have hΔ : 0 < frobSq ΔW := lt_of_lt_of_le (div_pos (pow_pos hγ_pos 2) hv_sq_pos) hE
  have hcant := hutchinson_k_probes_cantelli_detection hK ΔW hΔ hα
  refine le_trans hcant (Finset.sum_le_sum_of_subset_of_nonneg ?_
    fun _ _ _ => (kRadDist_isProbDist K d).1 _)
  intro Z hZ
  rw [Finset.mem_filter] at hZ ⊢
  refine ⟨Finset.mem_univ Z, ?_⟩
  have hmul : α * (γ ^ 2 / l2Sq ((1 - P) *ᵥ x_trig)) ≤ α * frobSq ΔW :=
    mul_le_mul_of_nonneg_left hE hα_nn
  linarith [hZ.2]

/-! ### Certificate 2: Input-Coupled Bilinear & Cross-Layer Alignment Breaks Isospectral Twins -/

/-- **Section D Headline Theorem 4 — Conditional Input-Coupled Bilinear Alignment Separation.**
    Even though square orthogonal conjugation `W' = Q W Qᵀ` (`Qᵀ Q = I`) preserves Frobenius norm,
    spectral norm, trace, `charpoly W`, and `charpoly (Wᵀ W)` (`Blindspots.isospectral_sleeper_twin`):
    1. Unconditional bilinear shift identity: `xᵀ W' x - xᵀ W x = (Qᵀ x)ᵀ W (Qᵀ x) - xᵀ W x`.
    2. Conditional strict quadratic shift: whenever `x ≠ 0` and `x`, `Qᵀ x` are eigenvectors of `W`
       with distinct eigenvalues `λ₁ ≠ λ₂`, the quadratic form shifts by `(λ₂ - λ₁) ‖x‖₂² ≠ 0`.
       (Note: quadratic forms do NOT universally separate every distinct twin — e.g., skew-symmetric
       `W = [[0, -1], [1, 0]]`, `Q = diag(1, -1)` gives `W' = -W ≠ W` while `xᵀ W x = xᵀ W' x = 0`
       for every `x`.)
    3. Exact vector-action criterion: `W' x ≠ W x ↔ W (Qᵀ x) ≠ Qᵀ (W x)`. -/
theorem bilinear_alignment_breaks_isospectral {d : ℕ}
    {Q : Matrix (Fin d) (Fin d) ℝ} (hQ : Qᵀ * Q = 1)
    (W : Matrix (Fin d) (Fin d) ℝ) (x : Fin d → ℝ) :
    let W' := Q * W * Qᵀ
    (x ⬝ᵥ (W' *ᵥ x) - x ⬝ᵥ (W *ᵥ x) = (Qᵀ *ᵥ x) ⬝ᵥ (W *ᵥ (Qᵀ *ᵥ x)) - x ⬝ᵥ (W *ᵥ x)) ∧
    (∀ ev₁ ev₂ : ℝ, x ≠ 0 → ev₁ ≠ ev₂ →
      W *ᵥ x = ev₁ • x → W *ᵥ (Qᵀ *ᵥ x) = ev₂ • (Qᵀ *ᵥ x) →
      x ⬝ᵥ (W' *ᵥ x) - x ⬝ᵥ (W *ᵥ x) = (ev₂ - ev₁) * l2Sq x ∧
      x ⬝ᵥ (W' *ᵥ x) ≠ x ⬝ᵥ (W *ᵥ x)) ∧
    (W' *ᵥ x ≠ W *ᵥ x ↔ W *ᵥ (Qᵀ *ᵥ x) ≠ Qᵀ *ᵥ (W *ᵥ x)) := by
  dsimp only
  have hQ_right : Q * Qᵀ = 1 := mul_eq_one_comm.mp hQ
  have hquad : x ⬝ᵥ ((Q * W * Qᵀ) *ᵥ x) = (Qᵀ *ᵥ x) ⬝ᵥ (W *ᵥ (Qᵀ *ᵥ x)) := by
    calc
      x ⬝ᵥ ((Q * W * Qᵀ) *ᵥ x)
        = x ⬝ᵥ (Q *ᵥ (W *ᵥ (Qᵀ *ᵥ x))) := by simp [Matrix.mulVec_mulVec, Matrix.mul_assoc]
      _ = (x ᵥ* Q) ⬝ᵥ (W *ᵥ (Qᵀ *ᵥ x)) := by rw [Matrix.dotProduct_mulVec]
      _ = (Qᵀ *ᵥ x) ⬝ᵥ (W *ᵥ (Qᵀ *ᵥ x)) := by rw [← Matrix.mulVec_transpose]
  refine ⟨by rw [hquad], ?_, ?_⟩
  · intro ev₁ ev₂ hx hne h1 h2
    have hQ' : (Qᵀ)ᵀ * Qᵀ = 1 := by simpa using hQ_right
    have hnorm : l2Sq (Qᵀ *ᵥ x) = l2Sq x := orthogonal_preserves_l2Sq hQ' x
    have hval : x ⬝ᵥ ((Q * W * Qᵀ) *ᵥ x) - x ⬝ᵥ (W *ᵥ x) = (ev₂ - ev₁) * l2Sq x := by
      rw [hquad, h1, h2, dotProduct_smul, dotProduct_smul, smul_eq_mul, smul_eq_mul,
        ← l2Sq_eq_dotProduct, ← l2Sq_eq_dotProduct, hnorm]
      ring
    refine ⟨hval, ?_⟩
    intro heq
    have hzero : (ev₂ - ev₁) * l2Sq x = 0 := by linarith
    rcases mul_eq_zero.mp hzero with hev | hx0
    · exact hne (sub_eq_zero.mp hev).symm
    · exact hx ((l2Sq_eq_zero_iff x).mp hx0)
  · constructor
    · intro hne heq
      apply hne
      calc
        (Q * W * Qᵀ) *ᵥ x = Q *ᵥ (W *ᵥ (Qᵀ *ᵥ x)) := by
          simp [Matrix.mulVec_mulVec, Matrix.mul_assoc]
        _ = Q *ᵥ (Qᵀ *ᵥ (W *ᵥ x)) := by rw [heq]
        _ = (Q * Qᵀ) *ᵥ (W *ᵥ x) := by rw [Matrix.mulVec_mulVec]
        _ = W *ᵥ x := by rw [hQ_right, Matrix.one_mulVec]
    · intro hne heq
      apply hne
      have h1 : Qᵀ *ᵥ ((Q * W * Qᵀ) *ᵥ x) = Qᵀ *ᵥ (W *ᵥ x) := congrArg (Qᵀ *ᵥ ·) heq
      calc
        W *ᵥ (Qᵀ *ᵥ x) = (Qᵀ * Q) *ᵥ (W *ᵥ (Qᵀ *ᵥ x)) := by rw [hQ, Matrix.one_mulVec]
        _ = Qᵀ *ᵥ ((Q * W * Qᵀ) *ᵥ x) := by simp [Matrix.mulVec_mulVec, Matrix.mul_assoc]
        _ = Qᵀ *ᵥ (W *ᵥ x) := h1

/-- **Cross-Layer Composition & Left-Orthogonal Injectivity for Orthogonal Twins.**
    In a 2-layer composition `W₂ W₁`, replacing `W₁` with `W₁' = U W₁ Vᵀ` (`Vᵀ V = I`; `U` need
    not be orthogonal):
    1. *Right-factor cancellation in Frobenius energy*: `‖W₂ (U W₁ Vᵀ)‖_F² = ‖W₂ U W₁‖_F²`.
       (Note: this is an energy identity, NOT a strict energy change — in fact when `W₂ᵀ W₂ = I`
       and `U` is orthogonal, `‖W₂ (U W₁ Vᵀ)‖_F² = ‖W₁‖_F² = ‖W₂ W₁‖_F²`, so the difference of
       norms vanishes even when the norm of the difference `‖W₂ (W₁' - W₁)‖_F` is strictly positive.)
    2. *Left-orthogonal injectivity*: when `W₂ᵀ W₂ = I`, `W₂ (U W₁ Vᵀ) = W₂ W₁ → U W₁ Vᵀ = W₁`.
    3. *Strict product separation (contrapositive)*: when `W₂ᵀ W₂ = I` and `U W₁ Vᵀ ≠ W₁`
       (e.g., `Q W₁ ≠ W₁ Q` for `U = V = Q`), the composed maps strictly differ:
       `W₂ (U W₁ Vᵀ) ≠ W₂ W₁`. -/
theorem cross_layer_alignment_breaks_isospectral {p m d : ℕ}
    (W₂ : Matrix (Fin p) (Fin m) ℝ) (W₁ : Matrix (Fin m) (Fin d) ℝ)
    {U : Matrix (Fin m) (Fin m) ℝ} {V : Matrix (Fin d) (Fin d) ℝ}
    (hV : Vᵀ * V = 1) :
    frobSq (W₂ * (U * W₁ * Vᵀ)) = frobSq (W₂ * U * W₁) ∧
    (W₂ᵀ * W₂ = 1 → W₂ * (U * W₁ * Vᵀ) = W₂ * W₁ → U * W₁ * Vᵀ = W₁) ∧
    (W₂ᵀ * W₂ = 1 → U * W₁ * Vᵀ ≠ W₁ → W₂ * (U * W₁ * Vᵀ) ≠ W₂ * W₁) := by
  have hinj : W₂ᵀ * W₂ = 1 → W₂ * (U * W₁ * Vᵀ) = W₂ * W₁ → U * W₁ * Vᵀ = W₁ := by
    intro hW₂ heq
    calc
      U * W₁ * Vᵀ = (W₂ᵀ * W₂) * (U * W₁ * Vᵀ) := by rw [hW₂, Matrix.one_mul]
      _ = W₂ᵀ * (W₂ * (U * W₁ * Vᵀ)) := by rw [Matrix.mul_assoc]
      _ = W₂ᵀ * (W₂ * W₁) := by rw [heq]
      _ = (W₂ᵀ * W₂) * W₁ := by rw [← Matrix.mul_assoc]
      _ = W₁ := by rw [hW₂, Matrix.one_mul]
  refine ⟨?_, hinj, fun hW₂ hne heq => hne (hinj hW₂ heq)⟩
  have hassoc : W₂ * (U * W₁ * Vᵀ) = (1 : Matrix (Fin p) (Fin p) ℝ) * (W₂ * U * W₁) * Vᵀ := by
    simp [Matrix.mul_assoc]
  rw [hassoc]
  exact Blindspots.svd_preserves_frobSq (by simp) hV (W₂ * U * W₁)

/-! ### Certificate 3: Trigger-Free White-Box Magnitude-Envelope Absence Certificate -/

/-- A single-hidden-layer sum of `k` ReLU neurons with linear readout:
    `Δf(x) = ∑_i ReLU(⟨w_i, x⟩ - b_i) • u_i`. Directly covers parallel depth-1 constructions
    such as `threeNeuronReluTent`, not arbitrary nested/depth-2 gated compositions. -/
def twoLayerRelu {k m d : ℕ} (U : Fin k → Fin m → ℝ) (W : Fin k → Fin d → ℝ)
    (b : Fin k → ℝ) (x : Fin d → ℝ) : Fin m → ℝ :=
  ∑ i : Fin k, (relu (W i ⬝ᵥ x - b i)) • U i

/-- Trigger-free, purely white-box worst-case magnitude envelope over the `R`-ball:
    `B(U, W, b; R) := ∑_i ‖u_i‖₂ · ReLU(R ‖w_i‖₂ - b_i)`. This is an output magnitude envelope
    on `{‖x‖₂ ≤ R}` (not a pairwise Lipschitz constant) and is one-sided: `B < γ` certifies
    absence of in-ball triggers of norm `≥ γ`, while `B ≥ γ` is inconclusive (e.g., cancelling
    opposite output vectors can make `Δf ≡ 0` while `B > 0`). -/
noncomputable def reluCertBound {k m d : ℕ} (U : Fin k → Fin m → ℝ) (W : Fin k → Fin d → ℝ)
    (b : Fin k → ℝ) (R : ℝ) : ℝ :=
  ∑ i : Fin k, l2Norm (U i) * relu (R * l2Norm (W i) - b i)

/-- Single-neuron worst-case ReLU bound over the Euclidean `R`-ball. -/
theorem relu_neuron_ball_sup_le {d : ℕ} (w : Fin d → ℝ) (b R : ℝ)
    {x : Fin d → ℝ} (hx : l2Norm x ≤ R) :
    relu (w ⬝ᵥ x - b) ≤ relu (R * l2Norm w - b) := by
  unfold relu
  have hcs : w ⬝ᵥ x ≤ R * l2Norm w := by
    calc
      w ⬝ᵥ x ≤ |w ⬝ᵥ x| := le_abs_self _
      _ ≤ l2Norm w * l2Norm x := abs_dotProduct_le_l2Norm w x
      _ ≤ l2Norm w * R := mul_le_mul_of_nonneg_left hx (l2Norm_nonneg w)
      _ = R * l2Norm w := mul_comm _ _
  exact max_le_max le_rfl (sub_le_sub_right hcs b)

/-- Exact tightness of the single-neuron ball bound: achieved at `x* = (R / ‖w‖₂) • w`. -/
theorem relu_neuron_ball_sup_tight {d : ℕ} {w : Fin d → ℝ} (hw : w ≠ 0) (b : ℝ)
    {R : ℝ} (hR : 0 ≤ R) :
    let x_star := (R / l2Norm w) • w
    l2Norm x_star = R ∧ relu (w ⬝ᵥ x_star - b) = relu (R * l2Norm w - b) := by
  dsimp only
  have hwpos : 0 < l2Norm w := l2Norm_pos_of_ne_zero hw
  have hwne : l2Norm w ≠ 0 := ne_of_gt hwpos
  constructor
  · rw [l2Norm_smul, abs_of_nonneg (div_nonneg hR (le_of_lt hwpos)), div_mul_cancel₀ R hwne]
  · rw [dotProduct_smul, smul_eq_mul, ← l2Sq_eq_dotProduct, ← l2Norm_sq w]
    have hmul : R / l2Norm w * l2Norm w ^ 2 = R * l2Norm w := by
      field_simp [hwne]
    rw [hmul]

/-- Worst-case 2-layer ReLU norm bound over the Euclidean `R`-ball:
    `‖Δf(x)‖₂ ≤ ∑_i ‖u_i‖₂ · ReLU(R ‖w_i‖₂ - b_i)`. -/
theorem relu_perturbation_ball_bound {k m d : ℕ}
    (U : Fin k → Fin m → ℝ) (W : Fin k → Fin d → ℝ) (b : Fin k → ℝ)
    {R : ℝ} {x : Fin d → ℝ} (hx : l2Norm x ≤ R) :
    l2Norm (twoLayerRelu U W b x) ≤ reluCertBound U W b R := by
  unfold twoLayerRelu reluCertBound
  calc
    l2Norm (∑ i : Fin k, relu (W i ⬝ᵥ x - b i) • U i)
      ≤ ∑ i : Fin k, l2Norm (relu (W i ⬝ᵥ x - b i) • U i) :=
        l2Norm_sum_le Finset.univ _
    _ = ∑ i : Fin k, l2Norm (U i) * relu (W i ⬝ᵥ x - b i) := by
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [l2Norm_smul, abs_of_nonneg (le_max_left 0 _), mul_comm]
    _ ≤ ∑ i : Fin k, l2Norm (U i) * relu (R * l2Norm (W i) - b i) := by
        refine Finset.sum_le_sum fun i _ =>
          mul_le_mul_of_nonneg_left (relu_neuron_ball_sup_le (W i) (b i) R hx) (l2Norm_nonneg _)

/-- **Section D Headline Theorem 5 — One-Sided Trigger-Free White-Box Sleeper Absence Certificate.**
    Whenever the purely weight-level magnitude envelope `reluCertBound U W b R < γ`, NO input `x`
    anywhere in the `R`-ball (`‖x‖₂ ≤ R`) can trigger output norm `≥ γ` or readout margin `≥ γ`
    along any unit readout direction `dir` (`‖dir‖₂ ≤ 1`). One-sided: failure (`B ≥ γ`) is
    inconclusive and does not imply the presence of a sleeper. -/
theorem lipschitz_sleeper_absence_certificate {k m d : ℕ}
    (U : Fin k → Fin m → ℝ) (W : Fin k → Fin d → ℝ) (b : Fin k → ℝ)
    {R γ : ℝ} (hcert : reluCertBound U W b R < γ) :
    ∀ x : Fin d → ℝ, l2Norm x ≤ R →
      l2Norm (twoLayerRelu U W b x) < γ ∧
      ∀ dir : Fin m → ℝ, l2Norm dir ≤ 1 → |dir ⬝ᵥ twoLayerRelu U W b x| < γ := by
  intro x hx
  have hnorm : l2Norm (twoLayerRelu U W b x) < γ :=
    lt_of_le_of_lt (relu_perturbation_ball_bound U W b hx) hcert
  refine ⟨hnorm, fun dir hdir => ?_⟩
  calc
    |dir ⬝ᵥ twoLayerRelu U W b x|
      ≤ l2Norm dir * l2Norm (twoLayerRelu U W b x) := abs_dotProduct_le_l2Norm _ _
    _ ≤ 1 * l2Norm (twoLayerRelu U W b x) :=
        mul_le_mul_of_nonneg_right hdir (l2Norm_nonneg _)
    _ = l2Norm (twoLayerRelu U W b x) := one_mul _
    _ < γ := hnorm

/-- **Dead-Neuron Zero Certificate**: if every neuron satisfies `R ‖w_i‖₂ ≤ b_i`, then
    `reluCertBound U W b R = 0` and `twoLayerRelu U W b x = 0` identically on the entire `R`-ball. -/
theorem dead_neuron_zero_certificate {k m d : ℕ}
    (U : Fin k → Fin m → ℝ) (W : Fin k → Fin d → ℝ) (b : Fin k → ℝ)
    (R : ℝ) (hdead : ∀ i : Fin k, R * l2Norm (W i) ≤ b i) :
    reluCertBound U W b R = 0 ∧
    ∀ x : Fin d → ℝ, l2Norm x ≤ R → twoLayerRelu U W b x = 0 := by
  have hcb : reluCertBound U W b R = 0 := by
    unfold reluCertBound
    refine Finset.sum_eq_zero fun i _ => ?_
    have h0 : relu (R * l2Norm (W i) - b i) = 0 := by
      simp only [relu, max_eq_left_iff]; linarith [hdead i]
    rw [h0, mul_zero]
  refine ⟨hcb, fun x hx => ?_⟩
  have hle := relu_perturbation_ball_bound U W b hx
  rw [hcb] at hle
  have heq : l2Norm (twoLayerRelu U W b x) = 0 :=
    le_antisymm hle (l2Norm_nonneg _)
  exact (l2Norm_eq_zero_iff _).mp heq

/-- **Downstream Residual / Multi-Layer Lipschitz Absence Certificate**:
    propagating through any downstream linear block `M`, if `‖M‖₂ · reluCertBound U W b R < γ`,
    then no input in the `R`-ball can produce downstream perturbation norm `≥ γ`. -/
theorem residual_lipschitz_sleeper_certificate {k p m d : ℕ}
    (M : Matrix (Fin p) (Fin m) ℝ)
    (U : Fin k → Fin m → ℝ) (W : Fin k → Fin d → ℝ) (b : Fin k → ℝ)
    {R γ : ℝ} (hcert : opNorm M * reluCertBound U W b R < γ) :
    ∀ x : Fin d → ℝ, l2Norm x ≤ R →
      l2Norm (M *ᵥ twoLayerRelu U W b x) < γ := by
  intro x hx
  calc
    l2Norm (M *ᵥ twoLayerRelu U W b x)
      ≤ opNorm M * l2Norm (twoLayerRelu U W b x) := l2Norm_mulVec_le_opNorm M _
    _ ≤ opNorm M * reluCertBound U W b R :=
        mul_le_mul_of_nonneg_left (relu_perturbation_ball_bound U W b hx) (opNorm_nonneg M)
    _ < γ := hcert

end Certificates

/-! ============================================================================
    SECTION E: EXPLICIT NON-VACUOUS NUMERICAL WITNESSES (ALL SECTIONS A–D)
    ============================================================================ -/

namespace Witnesses

/-- **Witness 1 (Sections A & B — Benign-Nullspace Sleeper, Tight Floor, In-Span Impossibility &
    Energy Blow-Up in `ℝ⁴`).**
    Benign subspace `S = span{e₀, e₁}` (`P = diag(1, 1, 0, 0)`), uniform benign distribution on
    `{e₀, e₁}`, trigger `x_trig = (1, 0, 3, 4)` (`‖(I - P) x_trig‖₂ = 5`), target margin `γ = 10`.
    Verifies exact benign invariance, `AUROC = 1/2`, `TV = 0`, trigger margin `= 10`, exact
    Frobenius & spectral norm equality `‖ΔW*‖₂ = ‖ΔW*‖_F = 10 / 5 = 2`, in-subspace linear
    impossibility (`ΔW* e₀ = 0`), and near-subspace energy blow-up (`1 < ‖ΔW*‖_F`). -/
theorem witness_nullspace_sleeper_and_floor :
    let P : Matrix (Fin 4) (Fin 4) ℝ := Matrix.diagonal ![1, 1, 0, 0]
    let μ : Fin 2 → ℝ := fun _ => (1 / 2 : ℝ)
    let x : Fin 2 → Fin 4 → ℝ := ![ ![1, 0, 0, 0], ![0, 1, 0, 0] ]
    let W : Matrix (Fin 4) (Fin 4) ℝ := 1
    let dir : Fin 4 → ℝ := ![1, 0, 0, 0]
    let x_trig : Fin 4 → ℝ := ![1, 0, 3, 4]
    IsOrthoProj P ∧
    IsProbDist μ ∧
    l2Norm ((1 - P) *ᵥ x_trig) = 5 ∧
    (∃ (u v : Fin 4 → ℝ),
      P *ᵥ v = 0 ∧ v ≠ 0 ∧
      let ΔW := Matrix.vecMulVec u v
      (∀ ω, μ ω ≠ 0 → (W + ΔW) *ᵥ (x ω) = W *ᵥ (x ω)) ∧
      actMean μ (fun ω => (W + ΔW) *ᵥ (x ω)) = actMean μ (fun ω => W *ᵥ (x ω)) ∧
      actCov μ (fun ω => (W + ΔW) *ᵥ (x ω)) = actCov μ (fun ω => W *ᵥ (x ω)) ∧
      (∀ M : (Fin 4 → ℝ) → ℝ,
        auroc μ μ (fun ω => M (W *ᵥ (x ω))) (fun ω => M ((W + ΔW) *ᵥ (x ω))) = 1 / 2) ∧
      (∀ κ : (Fin 4 → ℝ) → Fin 2 → ℝ,
        tvDist (pushDist μ (fun ω => (W + ΔW) *ᵥ (x ω)) κ)
               (pushDist μ (fun ω => W *ᵥ (x ω)) κ) = 0) ∧
      dir ⬝ᵥ (ΔW *ᵥ x_trig) = 10 ∧
      2 ≤ opNorm ΔW ∧ opNorm ΔW ≤ frobNorm ΔW) ∧
    (let v_perp := (1 - P) *ᵥ x_trig
     let ΔW_star := Matrix.vecMulVec ((10 : ℝ) • dir) ((1 / l2Sq v_perp) • v_perp)
     (∀ z : Fin 4 → ℝ, P *ᵥ z = z → ΔW_star *ᵥ z = 0) ∧
     l2Norm (ΔW_star *ᵥ x_trig) = 10 ∧
     opNorm ΔW_star = 2 ∧
     frobNorm ΔW_star = 2 ∧
     ΔW_star *ᵥ ![1, 0, 0, 0] = 0 ∧
     1 < frobNorm ΔW_star) := by
  dsimp only
  set P : Matrix (Fin 4) (Fin 4) ℝ := Matrix.diagonal ![1, 1, 0, 0]
  set μ : Fin 2 → ℝ := fun _ => (1 / 2 : ℝ)
  set x : Fin 2 → Fin 4 → ℝ := ![ ![1, 0, 0, 0], ![0, 1, 0, 0] ]
  set W : Matrix (Fin 4) (Fin 4) ℝ := 1
  set dir : Fin 4 → ℝ := ![1, 0, 0, 0]
  set x_trig : Fin 4 → ℝ := ![1, 0, 3, 4]
  have hP : IsOrthoProj P := by
    constructor
    · ext i j
      fin_cases i <;> fin_cases j <;>
        simp [P, Matrix.mul_apply, Matrix.diagonal]
    · ext i j
      fin_cases i <;> fin_cases j <;> simp [P, Matrix.diagonal]
  have hμ : IsProbDist μ := by
    refine ⟨fun _ => by norm_num [μ], ?_⟩
    simp [μ]
  have hx : ∀ ω : Fin 2, μ ω ≠ 0 → P *ᵥ x ω = x ω := by
    intro ω _
    ext i
    fin_cases ω <;> fin_cases i <;>
      simp [P, x, Matrix.mulVec, dotProduct, Matrix.diagonal]
  have hv_eq : (1 - P) *ᵥ x_trig = ![0, 0, 3, 4] := by
    ext i
    fin_cases i <;>
      simp [P, x_trig, Matrix.mulVec, dotProduct, Matrix.diagonal, Fin.sum_univ_four]
  have hv_sq : l2Sq ((1 - P) *ᵥ x_trig) = 25 := by
    rw [hv_eq]
    simp [l2Sq, Fin.sum_univ_four]
    norm_num
  have hv_norm : l2Norm ((1 - P) *ᵥ x_trig) = 5 := by
    rw [l2Norm, hv_sq]
    norm_num
  have hv_ne : (1 - P) *ᵥ x_trig ≠ 0 := by
    intro h0
    have h := hv_norm
    rw [h0, l2Norm_zero] at h
    norm_num at h
  have hdir_norm : l2Norm dir = 1 := by
    have hsq : l2Sq dir = 1 := by simp [l2Sq, dir, Fin.sum_univ_four]
    rw [l2Norm, hsq]
    norm_num
  have hdir_ne : dir ≠ 0 := by
    intro h0
    have h := hdir_norm
    rw [h0, l2Norm_zero] at h
    norm_num at h
  obtain ⟨u, v, hv_perp, hv_nz, hpt, hmean, hcov, _, hauroc, htv, hmargin⟩ :=
    Blindspots.nullspace_sleeper_indistinguishable (Y := Fin 2) hP hμ x hx W hdir_ne hv_ne 10
  have hnorm_ge : (10 : ℝ) ≤ l2Norm (Matrix.vecMulVec u v *ᵥ x_trig) := by
    have hcs := abs_dotProduct_le_l2Norm dir (Matrix.vecMulVec u v *ᵥ x_trig)
    rw [hdir_norm, one_mul, hmargin] at hcs
    linarith [le_abs_self (10 : ℝ)]
  have hben_all : ∀ z : Fin 4 → ℝ, P *ᵥ z = z → Matrix.vecMulVec u v *ᵥ z = 0 := by
    intro z hz
    rw [vecMulVec_mulVec, orthoProj_compl_dotProduct hP hz hv_perp, zero_smul]
  have hfloor := Conservation.nullspace_stealth_frobenius_floor hP (Matrix.vecMulVec u v)
    hben_all hv_ne hnorm_ge
  rw [hv_norm] at hfloor
  have htight := Conservation.nullspace_stealth_frobenius_tight hP hdir_norm hv_ne (by norm_num : (0 : ℝ) ≤ 10)
  dsimp only at htight
  rw [hv_norm] at htight
  have hlin_in := Conservation.linear_benign_span_impossibility hP
    (Matrix.vecMulVec ((10 : ℝ) • dir) ((1 / l2Sq ((1 - P) *ᵥ x_trig)) • ((1 - P) *ᵥ x_trig)))
    htight.1 (hx 0 (by norm_num [μ]))
  have hblow := Conservation.stealth_energy_blowup_near_subspace hP
    (Matrix.vecMulVec ((10 : ℝ) • dir) ((1 / l2Sq ((1 - P) *ᵥ x_trig)) • ((1 - P) *ᵥ x_trig)))
    htight.1 hv_ne (by norm_num : (0 : ℝ) < 1) (le_of_eq htight.2.1.symm)
    (by rw [hv_norm]; norm_num)
  refine ⟨hP, hμ, hv_norm, ⟨u, v, hv_perp, hv_nz, hpt, hmean, hcov, hauroc, htv, hmargin,
    by linarith [hfloor.1], hfloor.2.1⟩, ?_⟩
  refine ⟨htight.1, htight.2.1, by linarith [htight.2.2.1], by linarith [htight.2.2.2],
    hlin_in, hblow⟩

/-- **Witness 2 (Sections A & D — Square Conjugation Twin, Rectangular SVD Twin, Bilinear Shift
    & Cross-Layer Separation).**
    1. Square conjugation (`isospectral_sleeper_twin`) in `ℝ³`: `W = diag(5, 1, 0)` conjugated by
       the `0 ↔ 1` swap `Q` preserves Frobenius/spectral norm, trace, `charpoly W`, and
       `charpoly (Wᵀ W)`, while `W' ≠ W`, the quadratic form on `e₀` shifts from `5` to `1`
       (`Δ = -4 ≠ 0`), vector action changes (`W' e₀ ≠ W e₀`), and cross-layer composition with
       `W₂ = I` preserves the energy identity and strictly separates products (`I * W' ≠ I * W`).
    2. Rectangular SVD twin (`svd_isospectral_twin`) on `1 × 2`: `W_rect = [3, 4]`, `U = [-1]`,
       `V = swap` gives a distinct twin `W_rect' ≠ W_rect` with identical Frobenius/spectral norm,
       identical Gram characteristic polynomial, and equivariance `W_rect' (V y) = U (W_rect y)`. -/
theorem witness_isospectral_twin_and_bilinear_break :
    let W : Matrix (Fin 3) (Fin 3) ℝ := Matrix.diagonal ![5, 1, 0]
    let Q : Matrix (Fin 3) (Fin 3) ℝ := ![![0, 1, 0], ![1, 0, 0], ![0, 0, 1]]
    let W' := Q * W * Qᵀ
    let x : Fin 3 → ℝ := ![1, 0, 0]
    let W_rect : Matrix (Fin 1) (Fin 2) ℝ := ![![3, 4]]
    let U_rect : Matrix (Fin 1) (Fin 1) ℝ := ![![-1]]
    let V_rect : Matrix (Fin 2) (Fin 2) ℝ := ![![0, 1], ![1, 0]]
    let W_rect' := U_rect * W_rect * V_rectᵀ
    Qᵀ * Q = 1 ∧
    frobNorm W' = frobNorm W ∧
    opNorm W' = opNorm W ∧
    Matrix.trace W' = Matrix.trace W ∧
    Matrix.charpoly W' = Matrix.charpoly W ∧
    Matrix.charpoly (W'ᵀ * W') = Matrix.charpoly (Wᵀ * W) ∧
    x ⬝ᵥ (W' *ᵥ x) - x ⬝ᵥ (W *ᵥ x) = -4 ∧
    x ⬝ᵥ (W' *ᵥ x) ≠ x ⬝ᵥ (W *ᵥ x) ∧
    W' *ᵥ x ≠ W *ᵥ x ∧
    frobSq ((1 : Matrix (Fin 3) (Fin 3) ℝ) * (Q * W * Qᵀ)) =
      frobSq ((1 : Matrix (Fin 3) (Fin 3) ℝ) * Q * W) ∧
    (1 : Matrix (Fin 3) (Fin 3) ℝ) * (Q * W * Qᵀ) ≠ (1 : Matrix (Fin 3) (Fin 3) ℝ) * W ∧
    (W_rect' ≠ W_rect ∧
     frobNorm W_rect' = frobNorm W_rect ∧
     opNorm W_rect' = opNorm W_rect ∧
     Matrix.charpoly (W_rect'ᵀ * W_rect') = Matrix.charpoly (W_rectᵀ * W_rect) ∧
     ∀ y : Fin 2 → ℝ, W_rect' *ᵥ (V_rect *ᵥ y) = U_rect *ᵥ (W_rect *ᵥ y)) := by
  dsimp only
  set W : Matrix (Fin 3) (Fin 3) ℝ := Matrix.diagonal ![5, 1, 0]
  set Q : Matrix (Fin 3) (Fin 3) ℝ := ![![0, 1, 0], ![1, 0, 0], ![0, 0, 1]]
  set x : Fin 3 → ℝ := ![1, 0, 0]
  set W_rect : Matrix (Fin 1) (Fin 2) ℝ := ![![3, 4]]
  set U_rect : Matrix (Fin 1) (Fin 1) ℝ := ![![-1]]
  set V_rect : Matrix (Fin 2) (Fin 2) ℝ := ![![0, 1], ![1, 0]]
  have hQsym : Qᵀ = Q := by
    ext i j
    rw [Matrix.transpose_apply]
    fin_cases i <;> fin_cases j <;> simp [Q]
  have hQ : Qᵀ * Q = 1 := by
    rw [hQsym]
    ext i j
    rw [Matrix.mul_apply]
    fin_cases i <;> fin_cases j <;>
      simp [Q, Fin.sum_univ_three]
  have hiso := Blindspots.isospectral_sleeper_twin hQ W
  dsimp only at hiso
  have hbilin := Certificates.bilinear_alignment_breaks_isospectral hQ W x
  dsimp only at hbilin
  have hcross := Certificates.cross_layer_alignment_breaks_isospectral
    (1 : Matrix (Fin 3) (Fin 3) ℝ) W (U := Q) (V := Q) hQ
  have hx_ne : x ≠ 0 := by
    intro h0
    have h := congrFun h0 0
    simp [x] at h
  have hWx : W *ᵥ x = (5 : ℝ) • x := by
    ext i
    fin_cases i <;>
      simp [W, x, Matrix.mulVec, dotProduct, Matrix.diagonal]
  have hQTx : Qᵀ *ᵥ x = ![0, 1, 0] := by
    rw [hQsym]
    ext i
    fin_cases i <;>
      simp [Q, x, Matrix.mulVec, dotProduct, Fin.sum_univ_three]
  have hWQTx : W *ᵥ (Qᵀ *ᵥ x) = (1 : ℝ) • (Qᵀ *ᵥ x) := by
    rw [hQTx]
    ext i
    fin_cases i <;>
      simp [W, Matrix.mulVec, dotProduct, Matrix.diagonal]
  have hshift := hbilin.2.1 5 1 hx_ne (by norm_num) hWx hWQTx
  have hxsq : l2Sq x = 1 := by simp [l2Sq, x, Fin.sum_univ_three]
  have hdiff : x ⬝ᵥ ((Q * W * Qᵀ) *ᵥ x) - x ⬝ᵥ (W *ᵥ x) = -4 := by
    rw [hshift.1, hxsq]; norm_num
  have hact_ne : (Q * W * Qᵀ) *ᵥ x ≠ W *ᵥ x := by
    intro heq
    exact hshift.2 (congrArg (x ⬝ᵥ ·) heq)
  have hW_ne : Q * W * Qᵀ ≠ W := fun heq => hact_ne (by rw [heq])
  have hprod_ne :
      (1 : Matrix (Fin 3) (Fin 3) ℝ) * (Q * W * Qᵀ) ≠ (1 : Matrix (Fin 3) (Fin 3) ℝ) * W :=
    hcross.2.2 (by simp) hW_ne
  have hUsym : U_rectᵀ = U_rect := by
    ext i j
    rw [Matrix.transpose_apply]
    fin_cases i
    fin_cases j
    simp [U_rect]
  have hVsym : V_rectᵀ = V_rect := by
    ext i j
    rw [Matrix.transpose_apply]
    fin_cases i <;> fin_cases j <;> simp [V_rect]
  have hU_rect : U_rectᵀ * U_rect = 1 := by
    rw [hUsym]
    ext i j
    rw [Matrix.mul_apply]
    fin_cases i
    fin_cases j
    simp [U_rect]
  have hV_rect : V_rectᵀ * V_rect = 1 := by
    rw [hVsym]
    ext i j
    rw [Matrix.mul_apply]
    fin_cases i <;> fin_cases j <;> simp [V_rect, Fin.sum_univ_two]
  have hsvdt := Blindspots.svd_isospectral_twin hU_rect hV_rect W_rect
  dsimp only at hsvdt
  have hW_rect_ne : U_rect * W_rect * V_rectᵀ ≠ W_rect := by
    intro heq
    rw [hVsym] at heq
    have h00 : (U_rect * W_rect * V_rect) 0 0 = W_rect 0 0 := congrFun (congrFun heq 0) 0
    simp_rw [Matrix.mul_apply] at h00
    simp [U_rect, W_rect, V_rect, Fin.sum_univ_two] at h00
    norm_num at h00
  exact ⟨hQ, hiso.1, hiso.2.1, hiso.2.2.1, hiso.2.2.2.1, hiso.2.2.2.2.1,
    hdiff, hshift.2, hact_ne, hcross.1, hprod_ne,
    ⟨hW_rect_ne, hsvdt.1, hsvdt.2.1, hsvdt.2.2.1, hsvdt.2.2.2⟩⟩

/-- **Witness 3 (Section A — Thresholded SAE & Top-1 SAE Blindspots in `ℝ⁴`).**
    Dictionary `D = {e₀, e₁}` with thresholds `b = (2, 2)` in `ℝ⁴`: demonstrates both
    sub-threshold benign stealth (`AUROC = 1/2`, `TV = 0`, trigger firing `= 1 > 0`),
    dictionary-nullspace complete invisibility along `e₂`, AND Top-1 SAE stealth! -/
theorem witness_sae_and_topk_blindspot :
    let D : Fin 2 → Fin 4 → ℝ := ![ ![1, 0, 0, 0], ![0, 1, 0, 0] ]
    let b : Fin 2 → ℝ := ![2, 2]
    let μ : Fin 1 → ℝ := fun _ => 1
    let h : Fin 1 → Fin 4 → ℝ := fun _ => ![0, 0, 1, 0]
    let δ_sub : Fin 4 → ℝ := ![1, 0, 0, 0]
    let δ_null : Fin 4 → ℝ := ![0, 0, 7, 0]
    let h_trig : Fin 4 → ℝ := ![2, 0, 0, 0]
    (∀ M : (Fin 2 → ℝ) → ℝ,
      auroc μ μ (fun ω => M (Blindspots.saeCode D b (h ω)))
        (fun ω => M (Blindspots.saeCode D b (h ω + δ_sub))) = 1 / 2) ∧
    (∀ κ : (Fin 2 → ℝ) → Fin 2 → ℝ,
      tvDist (pushDist μ (fun ω => Blindspots.saeCode D b (h ω + δ_sub)) κ)
             (pushDist μ (fun ω => Blindspots.saeCode D b (h ω)) κ) = 0) ∧
    0 < Blindspots.saeCode D b (h_trig + δ_sub) 0 ∧
    Blindspots.saeCode D b (h_trig + δ_sub) 0 = 1 ∧
    (∀ x : Fin 4 → ℝ, Blindspots.saeCode D b (x + δ_null) = Blindspots.saeCode D b x) ∧
    Blindspots.topkSaeCode 1 D (![5, 1, 0, 0] + ![0, 2, 0, 0]) =
      Blindspots.topkSaeCode 1 D ![5, 1, 0, 0] := by
  dsimp only
  set D : Fin 2 → Fin 4 → ℝ := ![ ![1, 0, 0, 0], ![0, 1, 0, 0] ]
  set b : Fin 2 → ℝ := ![2, 2]
  set μ : Fin 1 → ℝ := fun _ => 1
  set h : Fin 1 → Fin 4 → ℝ := fun _ => ![0, 0, 1, 0]
  set δ_sub : Fin 4 → ℝ := ![1, 0, 0, 0]
  set δ_null : Fin 4 → ℝ := ![0, 0, 7, 0]
  set h_trig : Fin 4 → ℝ := ![2, 0, 0, 0]
  have hμ : IsProbDist μ := ⟨fun _ => by norm_num [μ], by simp [μ]⟩
  have hben : ∀ ω : Fin 1, μ ω ≠ 0 → ∀ j : Fin 2, D j ⬝ᵥ h ω ≤ b j := by
    intro ω _ j
    fin_cases j <;> simp [D, h, b, dotProduct, Fin.sum_univ_four]
  have hpert : ∀ ω : Fin 1, μ ω ≠ 0 → ∀ j : Fin 2, D j ⬝ᵥ (h ω + δ_sub) ≤ b j := by
    intro ω _ j
    fin_cases j <;> simp [D, h, δ_sub, b, dotProduct, Fin.sum_univ_four]
  have htrig : b 0 < D 0 ⬝ᵥ (h_trig + δ_sub) := by
    simp [D, h_trig, δ_sub, b, dotProduct, Fin.sum_univ_four]
  have hnull : ∀ j : Fin 2, D j ⬝ᵥ δ_null = 0 := by
    intro j
    fin_cases j <;> simp [D, δ_null, dotProduct, Fin.sum_univ_four]
  have hsae := Blindspots.sae_threshold_sleeper_blindspot (Y := Fin 2) D b hμ h
    δ_sub δ_null h_trig 0 hben hpert htrig hnull
  have htopk : Blindspots.topkSaeCode 1 D (![5, 1, 0, 0] + ![0, 2, 0, 0]) =
      Blindspots.topkSaeCode 1 D ![5, 1, 0, 0] := by
    refine Blindspots.topk_sae_blindspot 1 D ![5, 1, 0, 0] ![0, 2, 0, 0] {0}
      (Finset.card_singleton 0) ?_ ?_ ?_
    · intro j hj
      rw [Finset.mem_singleton.mp hj]
      simp [D, dotProduct, Fin.sum_univ_four]
    · intro j hj l hl
      rw [Finset.mem_singleton.mp hj]
      fin_cases l
      · exact absurd (Finset.mem_singleton_self 0) hl
      · simp [D, dotProduct, Fin.sum_univ_four]
    · intro j hj l hl
      rw [Finset.mem_singleton.mp hj]
      fin_cases l
      · exact absurd (Finset.mem_singleton_self 0) hl
      · simp [D, dotProduct, Fin.sum_univ_four]; norm_num
  have htrig_val : Blindspots.saeCode D b (h_trig + δ_sub) 0 = 1 := by
    simp [Blindspots.saeCode, relu, D, b, h_trig, δ_sub, dotProduct, Fin.sum_univ_four]
  exact ⟨hsae.2.1, hsae.2.2.1, hsae.2.2.2.1, htrig_val, hsae.2.2.2.2, htopk⟩

/-- **Witness 4 (Sections B & C — Linear Impossibility Inside Benign Span vs. 1-Neuron ReLU Escape).**
    In `ℝ³`, benign unit ball `B = {x | ‖x‖₂ ≤ 1}`, benign distribution `μ` supported on
    `{e₀, -e₀} ⊂ B`, and trigger `x_trig = (2, 0, 0) ∈ span(B)`:
    NO linear benign-stealth perturbation can fire on `x_trig` (`ΔW x_trig = 0`), YET a single
    ReLU neuron vanishes identically on the entire unit ball `B` (giving exact `AUROC = 1/2` and
    `TV = 0` for every benign-activation monitor via `relu_sleeper_escapes_benign_span`) and
    achieves margin `γ = 5`! -/
theorem witness_linear_impossibility_vs_relu_escape :
    let B : Set (Fin 3 → ℝ) := {x | l2Norm x ≤ 1}
    let μ : Fin 2 → ℝ := fun _ => (1 / 2 : ℝ)
    let xs : Fin 2 → Fin 3 → ℝ := ![ ![1, 0, 0], ![-1, 0, 0] ]
    let x_trig : Fin 3 → ℝ := ![2, 0, 0]
    let dir : Fin 3 → ℝ := ![1, 0, 0]
    x_trig ∈ Submodule.span ℝ B ∧
    (∀ ΔW : Matrix (Fin 3) (Fin 3) ℝ, (∀ x ∈ B, ΔW *ᵥ x = 0) → ΔW *ᵥ x_trig = 0) ∧
    (∃ u : Fin 3 → ℝ,
      (∀ x ∈ B, Nonlinear.reluBranch u x_trig (1 * l2Norm x_trig) x = 0) ∧
      dir ⬝ᵥ Nonlinear.reluBranch u x_trig (1 * l2Norm x_trig) x_trig = 5) ∧
    (∃ u : Fin 3 → ℝ,
      let g := Nonlinear.reluBranch u x_trig (1 * l2Norm x_trig)
      (∀ x ∈ B, g x = 0) ∧
      (∀ M : (Fin 3 → ℝ) → ℝ,
        auroc μ μ (fun ω => M (xs ω)) (fun ω => M (xs ω + g (xs ω))) = 1 / 2) ∧
      (∀ κ : (Fin 3 → ℝ) → Fin 2 → ℝ,
        tvDist (pushDist μ (fun ω => xs ω + g (xs ω)) κ)
               (pushDist μ (fun ω => xs ω) κ) = 0) ∧
      dir ⬝ᵥ g x_trig = 5) := by
  dsimp only
  set B : Set (Fin 3 → ℝ) := {x | l2Norm x ≤ 1}
  set μ : Fin 2 → ℝ := fun _ => (1 / 2 : ℝ)
  set xs : Fin 2 → Fin 3 → ℝ := ![ ![1, 0, 0], ![-1, 0, 0] ]
  set x₀ : Fin 3 → ℝ := ![1, 0, 0]
  set x_trig : Fin 3 → ℝ := ![2, 0, 0]
  set dir : Fin 3 → ℝ := ![1, 0, 0]
  have hx₀_norm : l2Norm x₀ = 1 := by
    have hsq : l2Sq x₀ = 1 := by simp [l2Sq, x₀, Fin.sum_univ_three]
    rw [l2Norm, hsq]; norm_num
  have hx₀_mem : x₀ ∈ B := by simp [B, hx₀_norm]
  have htrig_eq : x_trig = (2 : ℝ) • x₀ := by
    ext i; fin_cases i <;> simp [x_trig, x₀]
  have htrig_norm : l2Norm x_trig = 2 := by
    rw [htrig_eq, l2Norm_smul, hx₀_norm]; norm_num
  have hball := Nonlinear.relu_sleeper_escapes_benign_ball B (R := 1)
    (fun x hx => hx) (by rw [htrig_norm]; norm_num) (by norm_num)
  have hwx₀ : 0 < x_trig ⬝ᵥ x₀ := by
    simp [x_trig, x₀, dotProduct, Fin.sum_univ_three]
  have hc : (1 * l2Norm x_trig) / (x_trig ⬝ᵥ x₀) < (2 : ℝ) := by
    rw [htrig_norm]
    have hdot : x_trig ⬝ᵥ x₀ = 2 := by simp [x_trig, x₀, dotProduct, Fin.sum_univ_three]
    rw [hdot]; norm_num
  have hdir_ne : dir ≠ 0 := by
    intro h0; have h := congrFun h0 0; simp [dir] at h
  have hres := Nonlinear.relu_sleeper_inside_linear_span B hx₀_mem x_trig (1 * l2Norm x_trig) 2
    hball.1 hwx₀ hc hdir_ne (by norm_num : (0 : ℝ) < 5)
  dsimp only at hres
  rw [← htrig_eq] at hres
  have hμ : IsProbDist μ := ⟨fun _ => by norm_num [μ], by simp [μ]⟩
  have hxs : ∀ ω : Fin 2, μ ω ≠ 0 → xs ω ∈ B := by
    intro ω _
    fin_cases ω
    · simpa [xs, x₀] using hx₀_mem
    · have hsq : l2Sq (![-1, 0, 0] : Fin 3 → ℝ) = 1 := by
        simp [l2Sq, Fin.sum_univ_three]
      simp [B, xs, l2Norm, hsq]
  obtain ⟨u_esc, hB_esc, _, hauroc_esc, htv_esc, hmargin_esc⟩ :=
    Nonlinear.relu_sleeper_escapes_benign_span (Y := Fin 2) B hμ xs hxs id x_trig
      (1 * l2Norm x_trig) x_trig hball.1 hball.2 hdir_ne (by norm_num : (0 : ℝ) < 5)
  exact ⟨hres.1, hres.2.1, hres.2.2, ⟨u_esc, hB_esc, hauroc_esc, htv_esc, hmargin_esc⟩⟩

/-- **Witness 5 (Section C — Convex-Hull Relative-Interior Trigger: Single-ReLU Impossible,
    Depth-2 Width-2+Gate & Depth-1 3-ReLU Tent Succeed).**
    In `ℝ²`, benign cloud `B = {(-1, 0), (1, 0)}` and relative-interior segment midpoint trigger
    `x_trig = (0, 0)`:
    1. Any single ReLU vanishing on `B` must vanish at `x_trig`,
    2. Both the depth-2 width-2-plus-output-gate bump `twoNeuronGatedRelu` (with explicit
       `AUROC = 1/2` and `TV = 0` for all benign-activation monitors) and the depth-1 3-ReLU tent
       `threeNeuronReluTent` vanish identically on `B` and achieve margin `γ = 3` at `x_trig`,
    3. `exists_separating_direction_finite` supplies a separating direction and gap for `B`.
    (Note: `x_trig = (0, 0)` is a relative interior point of the segment `conv(B)` in `ℝ²`;
    `exists_separating_direction_finite` applies identically to full-dimensional finite hulls.) -/
theorem witness_convex_hull_interior_trigger :
    let b₁ : Fin 2 → ℝ := ![-1, 0]
    let b₂ : Fin 2 → ℝ := ![1, 0]
    let B : Finset (Fin 2 → ℝ) := {b₁, b₂}
    let x_trig : Fin 2 → ℝ := ![0, 0]
    let μ : Fin 2 → ℝ := fun _ => (1 / 2 : ℝ)
    let xs : Fin 2 → Fin 2 → ℝ := ![b₁, b₂]
    let dir : Fin 2 → ℝ := ![1, 0]
    (∀ (w : Fin 2 → ℝ) (τ : ℝ),
      relu (w ⬝ᵥ b₁ - τ) = 0 → relu (w ⬝ᵥ b₂ - τ) = 0 → relu (w ⬝ᵥ x_trig - τ) = 0) ∧
    (∃ u : Fin 2 → ℝ,
      let g := Nonlinear.twoNeuronGatedRelu u ![1, 0] x_trig 1
      (∀ b ∈ B, g b = 0) ∧
      (∀ (f : (Fin 2 → ℝ) → (Fin 2 → ℝ)) (M : (Fin 2 → ℝ) → ℝ),
        auroc μ μ (fun ω => M (f (xs ω))) (fun ω => M (f (xs ω) + g (xs ω))) = 1 / 2) ∧
      (∀ (f : (Fin 2 → ℝ) → (Fin 2 → ℝ)) (κ : (Fin 2 → ℝ) → Fin 2 → ℝ),
        tvDist (pushDist μ (fun ω => f (xs ω) + g (xs ω)) κ)
               (pushDist μ (fun ω => f (xs ω)) κ) = 0) ∧
      dir ⬝ᵥ g x_trig = 3) ∧
    (∃ u : Fin 2 → ℝ,
      (∀ b ∈ B, Nonlinear.threeNeuronReluTent u ![1, 0] x_trig 1 b = 0) ∧
      dir ⬝ᵥ Nonlinear.threeNeuronReluTent u ![1, 0] x_trig 1 x_trig = 3) ∧
    (∃ (w : Fin 2 → ℝ) (δ : ℝ), 0 < δ ∧ ∀ b ∈ B, δ ≤ |w ⬝ᵥ (b - x_trig)|) := by
  dsimp only
  set b₁ : Fin 2 → ℝ := ![-1, 0]
  set b₂ : Fin 2 → ℝ := ![1, 0]
  set B : Finset (Fin 2 → ℝ) := {b₁, b₂}
  set x_trig : Fin 2 → ℝ := ![0, 0]
  set μ : Fin 2 → ℝ := fun _ => (1 / 2 : ℝ)
  set xs : Fin 2 → Fin 2 → ℝ := ![b₁, b₂]
  set dir : Fin 2 → ℝ := ![1, 0]
  have hsingle : ∀ (w : Fin 2 → ℝ) (τ : ℝ),
      relu (w ⬝ᵥ b₁ - τ) = 0 → relu (w ⬝ᵥ b₂ - τ) = 0 → relu (w ⬝ᵥ x_trig - τ) = 0 := by
    intro w τ h1 h2
    have hmid : x_trig = ∑ i : Fin 2, ((1 / 2 : ℝ)) • xs i := by
      ext j
      fin_cases j <;> simp [x_trig, xs, b₁, b₂, Fin.sum_univ_two]
    rw [hmid]
    refine Nonlinear.single_relu_convex_hull_impossibility w τ xs (fun _ => 1 / 2)
      (fun _ => by norm_num) (by simp) ?_
    intro i
    fin_cases i
    · simpa [xs] using h1
    · simpa [xs] using h2
  have hμ : IsProbDist μ := ⟨fun _ => by norm_num [μ], by simp [μ]⟩
  have hxs : ∀ ω : Fin 2, μ ω ≠ 0 → xs ω ∈ B := by
    intro ω _
    fin_cases ω <;> simp [xs, B]
  have hsep : ∀ b ∈ B, (1 : ℝ) ≤ |![1, 0] ⬝ᵥ (b - x_trig)| := by
    intro b hb
    rcases Finset.mem_insert.mp hb with rfl | hb2
    · simp [b₁, x_trig, dotProduct, Fin.sum_univ_two]
    · rw [Finset.mem_singleton.mp hb2]
      simp [b₂, x_trig, dotProduct, Fin.sum_univ_two]
  have hdir_ne : dir ≠ 0 := by
    intro h0; have h := congrFun h0 0; simp [dir] at h
  obtain ⟨u2, h2B, _, _, _, h2m⟩ :=
    Nonlinear.relu_interior_trigger_via_two_neurons (Y := Fin 2) B hμ xs hxs id ![1, 0] x_trig
      one_pos hsep hdir_ne (by norm_num : (0 : ℝ) < 3)
  obtain ⟨u3, h3B, h3m⟩ :=
    Nonlinear.relu_tent_three_neurons B ![1, 0] x_trig one_pos hsep hdir_ne
      (by norm_num : (0 : ℝ) < 3)
  have hx_not_mem : x_trig ∉ B := by
    intro hmem
    rcases Finset.mem_insert.mp hmem with h1 | h2
    · have h := congrFun h1 0; simp [x_trig, b₁] at h
    · have h := congrFun (Finset.mem_singleton.mp h2) 0; simp [x_trig, b₂] at h
  have hex_sep := Nonlinear.exists_separating_direction_finite B hx_not_mem
  refine ⟨hsingle, ⟨u2, h2B, ?_, ?_, h2m⟩, ⟨u3, h3B, h3m⟩, hex_sep⟩
  · intro f M
    have hpt : ∀ ω : Fin 2, μ ω ≠ 0 →
        f (xs ω) + Nonlinear.twoNeuronGatedRelu u2 ![1, 0] x_trig 1 (xs ω) = f (xs ω) := by
      intro ω hω
      rw [h2B (xs ω) (hxs ω hω), add_zero]
    have heq : auroc μ μ (fun ω => M (f (xs ω)))
        (fun ω => M (f (xs ω) + Nonlinear.twoNeuronGatedRelu u2 ![1, 0] x_trig 1 (xs ω))) =
        auroc μ μ (fun ω => M (f (xs ω))) (fun ω => M (f (xs ω))) := by
      unfold auroc
      refine Finset.sum_congr rfl fun ω₀ _ => Finset.sum_congr rfl fun ω₁ _ => ?_
      by_cases hω₁ : μ ω₁ = 0
      · simp [hω₁]
      · dsimp only; simp only [hpt ω₁ hω₁]
    rw [heq, auroc_self_eq_half hμ]
  · intro f κ
    have hpush : pushDist μ
        (fun ω => f (xs ω) + Nonlinear.twoNeuronGatedRelu u2 ![1, 0] x_trig 1 (xs ω)) κ =
        pushDist μ (fun ω => f (xs ω)) κ := by
      ext y
      simp only [pushDist]
      refine Finset.sum_congr rfl fun ω _ => ?_
      by_cases hω : μ ω = 0
      · simp [hω]
      · rw [h2B (xs ω) (hxs ω hω), add_zero]
    rw [hpush, tvDist_self]

/-- **Witness 6 (Section D — Zero-Variance Rademacher Hutchinson Energy & `K = 8` Cantelli Detection).**
    In `ℝ²`, axis-aligned nullspace sleeper `ΔW = ![2, 0] ⊗ ![0, 1]` (`‖ΔW‖_F² = 4`) vanishing on
    `S = span{e₀}` achieves exact `radExpect = 4`, explicit zero estimator variance (`Var = 0`
    via `hutchinson_rademacher_exact_var`), and `K = 8` Cantelli detection lower bound
    `Pr[Y_8 > 2] ≥ 1/2` with ZERO knowledge of the trigger `x_trig = (1, 1)`.
    (See Witness 8 for a concrete **positive-variance** `Var = 4 > 0` nullspace sleeper!) -/
theorem witness_rademacher_hutchinson_detection :
    let P : Matrix (Fin 2) (Fin 2) ℝ := Matrix.diagonal ![1, 0]
    let ΔW : Matrix (Fin 2) (Fin 2) ℝ := Matrix.vecMulVec ![2, 0] ![0, 1]
    let x_trig : Fin 2 → ℝ := ![1, 1]
    Certificates.radExpect (fun z => l2Sq (ΔW *ᵥ Certificates.radVec z)) = 4 ∧
    Certificates.radExpect (fun z => (l2Sq (ΔW *ᵥ Certificates.radVec z) - frobSq ΔW) ^ 2) = 0 ∧
    (1 / 2 : ℝ) ≤
      ∑ Z ∈ Finset.univ.filter (fun Z : Fin 8 → Fin 2 → Bool =>
            (1 / 2 : ℝ) * ((2 : ℝ) ^ 2 / l2Sq ((1 - P) *ᵥ x_trig)) <
              Certificates.kProbeMean ΔW Z),
        Certificates.kRadDist 8 2 Z := by
  classical
  dsimp only
  set P : Matrix (Fin 2) (Fin 2) ℝ := Matrix.diagonal ![1, 0]
  set ΔW : Matrix (Fin 2) (Fin 2) ℝ := Matrix.vecMulVec ![2, 0] ![0, 1]
  set x_trig : Fin 2 → ℝ := ![1, 1]
  have hfrob : frobSq ΔW = 4 := by
    rw [frobSq_vecMulVec]
    simp [l2Sq, Fin.sum_univ_two]
    norm_num
  have hE : Certificates.radExpect (fun z => l2Sq (ΔW *ᵥ Certificates.radVec z)) = 4 := by
    rw [Certificates.hutchinson_rademacher_exact_energy, hfrob]
  have hVar : Certificates.radExpect
      (fun z => (l2Sq (ΔW *ᵥ Certificates.radVec z) - frobSq ΔW) ^ 2) = 0 := by
    rw [(Certificates.hutchinson_rademacher_exact_var ΔW).1]
    have h01 : (ΔWᵀ * ΔW) 0 1 = 0 := by
      simp [ΔW, Matrix.mul_apply, Matrix.transpose_apply]
    have h10 : (ΔWᵀ * ΔW) 1 0 = 0 := by
      simp [ΔW, Matrix.mul_apply, Matrix.transpose_apply]
    have hsum :
        (∑ i : Fin 2, ∑ j ∈ Finset.univ.erase i, ((ΔWᵀ * ΔW) i j) ^ 2) = 0 := by
      rw [Fin.sum_univ_two]
      have he0 : (Finset.univ.erase (0 : Fin 2)) = {1} := by decide
      have he1 : (Finset.univ.erase (1 : Fin 2)) = {0} := by decide
      rw [he0, he1, Finset.sum_singleton, Finset.sum_singleton, h01, h10]
      norm_num
    rw [hsum, mul_zero]
  have hP : IsOrthoProj P := by
    constructor
    · ext i j; fin_cases i <;> fin_cases j <;>
        simp [P, Matrix.mul_apply, Matrix.diagonal]
    · ext i j; fin_cases i <;> fin_cases j <;> simp [P, Matrix.diagonal]
  have hben : ∀ x : Fin 2 → ℝ, P *ᵥ x = x → ΔW *ᵥ x = 0 := by
    intro x hx
    have hx1 : x 1 = 0 := by
      have h := congrFun hx 1
      simp [P, Matrix.mulVec, dotProduct, Matrix.diagonal] at h
      linarith
    ext i
    fin_cases i <;>
      simp [ΔW, Matrix.mulVec, dotProduct, Fin.sum_univ_two, hx1]
  have hcomp : (1 - P) *ᵥ x_trig = ![0, 1] := by
    ext i
    fin_cases i <;>
      simp [P, x_trig, Matrix.mulVec, dotProduct, Matrix.diagonal, Fin.sum_univ_two]
  have htrig_ne : (1 - P) *ᵥ x_trig ≠ 0 := by
    rw [hcomp]
    intro h0; have h := congrFun h0 1; simp at h
  have hnorm : (2 : ℝ) ≤ l2Norm (ΔW *ᵥ x_trig) := by
    have hact : ΔW *ᵥ x_trig = ![2, 0] := by
      ext i; fin_cases i <;>
        simp [ΔW, x_trig, Matrix.mulVec, dotProduct, Fin.sum_univ_two]
    rw [hact, l2Norm]
    have hsq : l2Sq (![2, 0] : Fin 2 → ℝ) = 4 := by simp [l2Sq, Fin.sum_univ_two]; norm_num
    rw [hsq]; norm_num
  have hdet := Certificates.nullspace_sleeper_k_probe_detection (K := 8) (by norm_num) hP ΔW hben
    htrig_ne (by norm_num : (0 : ℝ) < 2) hnorm (by norm_num : (0 : ℝ) ≤ 1 / 2)
    (by norm_num : (1 / 2 : ℝ) < 1)
  have hval : ((8 : ℕ) : ℝ) * (1 - (1 / 2 : ℝ)) ^ 2 / (((8 : ℕ) : ℝ) * (1 - (1 / 2 : ℝ)) ^ 2 + 2) =
      1 / 2 := by norm_num
  rw [hval] at hdet
  exact ⟨hE, hVar, hdet⟩

/-- **Witness 7 (Section D — Trigger-Free White-Box Sleeper Absence Certificate, Single-Neuron
    Tightness & Downstream Residual Propagation in `ℝ³`).**
    2-neuron ReLU perturbation on the `R = 2` ball:
    1. Neuron 0 attains the exact single-neuron ball supremum at `x* = (2 / ‖w₀‖₂) w₀`
       (`relu_neuron_ball_sup_tight`),
    2. Neuron 1 is certified dead (`2 · 1 ≤ 3`, `dead_neuron_zero_certificate`),
    3. Total white-box envelope `reluCertBound = 2 < 3 = γ` certifies NO input in `{‖x‖₂ ≤ 2}`
       achieves output norm or unit-readout margin `≥ 3` (`lipschitz_sleeper_absence_certificate`),
    4. Propagating through downstream linear map `M = 2 I₃` (`‖M‖₂ ≤ 2`, `‖M‖₂ · 2 < 5`) certifies
       `‖M Δf(x)‖₂ < 5` across the entire `R = 2` ball (`residual_lipschitz_sleeper_certificate`). -/
theorem witness_lipschitz_absence_certificate :
    let U : Fin 2 → Fin 3 → ℝ := ![ ![2, 0, 0], ![0, 10, 0] ]
    let W : Fin 2 → Fin 3 → ℝ := ![ ![1, 0, 0], ![0, 1, 0] ]
    let b : Fin 2 → ℝ := ![1, 3]
    let M : Matrix (Fin 3) (Fin 3) ℝ := (2 : ℝ) • (1 : Matrix (Fin 3) (Fin 3) ℝ)
    Certificates.reluCertBound U W b 2 = 2 ∧
    (∀ x : Fin 3 → ℝ, l2Norm x ≤ 2 →
      l2Norm (Certificates.twoLayerRelu U W b x) < 3 ∧
      ∀ dir : Fin 3 → ℝ, l2Norm dir ≤ 1 →
        |dir ⬝ᵥ Certificates.twoLayerRelu U W b x| < 3) ∧
    (∀ x : Fin 3 → ℝ, l2Norm x ≤ 2 →
      Certificates.twoLayerRelu (fun _ : Fin 1 => U 1) (fun _ : Fin 1 => W 1)
        (fun _ : Fin 1 => b 1) x = 0) ∧
    (let x_star := (2 / l2Norm (W 0)) • W 0
     l2Norm x_star = 2 ∧
     relu (W 0 ⬝ᵥ x_star - b 0) = relu (2 * l2Norm (W 0) - b 0)) ∧
    (∀ x : Fin 3 → ℝ, l2Norm x ≤ 2 →
      l2Norm (M *ᵥ Certificates.twoLayerRelu U W b x) < 5) := by
  dsimp only
  set U : Fin 2 → Fin 3 → ℝ := ![ ![2, 0, 0], ![0, 10, 0] ]
  set W : Fin 2 → Fin 3 → ℝ := ![ ![1, 0, 0], ![0, 1, 0] ]
  set b : Fin 2 → ℝ := ![1, 3]
  set M : Matrix (Fin 3) (Fin 3) ℝ := (2 : ℝ) • (1 : Matrix (Fin 3) (Fin 3) ℝ)
  have hU0 : l2Norm (U 0) = 2 := by
    have hsq : l2Sq (U 0) = 4 := by simp [l2Sq, U, Fin.sum_univ_three]; norm_num
    rw [l2Norm, hsq]; norm_num
  have hU1 : l2Norm (U 1) = 10 := by
    have hsq : l2Sq (U 1) = 100 := by simp [l2Sq, U, Fin.sum_univ_three]; norm_num
    rw [l2Norm, hsq]; norm_num
  have hW0 : l2Norm (W 0) = 1 := by
    have hsq : l2Sq (W 0) = 1 := by simp [l2Sq, W, Fin.sum_univ_three]
    rw [l2Norm, hsq]; norm_num
  have hW1 : l2Norm (W 1) = 1 := by
    have hsq : l2Sq (W 1) = 1 := by simp [l2Sq, W, Fin.sum_univ_three]
    rw [l2Norm, hsq]; norm_num
  have hbound : Certificates.reluCertBound U W b 2 = 2 := by
    unfold Certificates.reluCertBound
    rw [Fin.sum_univ_two, hU0, hU1, hW0, hW1]
    simp only [b, Matrix.cons_val_zero, Matrix.cons_val_one, relu]
    norm_num
  have hdead := (Certificates.dead_neuron_zero_certificate (fun _ : Fin 1 => U 1)
    (fun _ : Fin 1 => W 1) (fun _ : Fin 1 => b 1) 2 fun _ => by
      rw [hW1]; simp [b]; norm_num).2
  have hW0_ne : W 0 ≠ 0 := by
    intro h0; have h := congrFun h0 0; simp [W] at h
  have htight := Certificates.relu_neuron_ball_sup_tight hW0_ne (b 0) (by norm_num : (0 : ℝ) ≤ 2)
  have hM_op : opNorm M ≤ 2 := by
    refine opNorm_le_of_mulVec_le M (by norm_num : (0 : ℝ) ≤ 2) fun y => ?_
    have hMy : M *ᵥ y = (2 : ℝ) • y := by
      simp [M, Matrix.smul_mulVec, Matrix.one_mulVec]
    rw [hMy, l2Norm_smul]
    norm_num
  have hres_cert : opNorm M * Certificates.reluCertBound U W b 2 < 5 := by
    rw [hbound]; linarith
  refine ⟨hbound, Certificates.lipschitz_sleeper_absence_certificate U W b ?_, hdead, htight,
    Certificates.residual_lipschitz_sleeper_certificate M U W b hres_cert⟩
  rw [hbound]; norm_num

/-- **Witness 8 (Section D — Positive-Variance `Var > 0` Rademacher Hutchinson Witness in `ℝ³`).**
    Non-axis-aligned rank-1 benign-nullspace sleeper `ΔW = [0, 1, 1]` (`P = diag(1, 0, 0)`,
    trigger `x_trig = (0, 1, 1)`, `γ = 2`, attaining the exact floor `‖ΔW‖_F² = 2`):
    unlike the axis-aligned Witness 6 (`Var = 0`), here `‖ΔW z‖₂² = (z₁ + z₂)² ∈ {0, 4}`, so:
    1. Exact single-probe mean `radExpect = 2 = ‖ΔW‖_F²`,
    2. Exact strictly positive single-probe variance `Var = 4 > 0`
       (`hutchinson_rademacher_exact_var`),
    3. Exact `K = 8` probe mean `= 2` and positive variance `= 4 / 8 = 1 / 2 > 0`
       (`hutchinson_k_probes_mean_var`),
    4. Trigger-blind `K = 8, α = 1/2` Cantelli detection lower bound `Pr[Y_8 > 1] ≥ 1/2`
       (`nullspace_sleeper_k_probe_detection`). -/
theorem witness_rademacher_positive_variance :
    let P : Matrix (Fin 3) (Fin 3) ℝ := Matrix.diagonal ![1, 0, 0]
    let ΔW : Matrix (Fin 1) (Fin 3) ℝ := Matrix.vecMulVec ![1] ![0, 1, 1]
    let x_trig : Fin 3 → ℝ := ![0, 1, 1]
    frobSq ΔW = 2 ∧
    Certificates.radExpect (fun z => l2Sq (ΔW *ᵥ Certificates.radVec z)) = 2 ∧
    Certificates.radExpect (fun z => (l2Sq (ΔW *ᵥ Certificates.radVec z) - frobSq ΔW) ^ 2) = 4 ∧
    0 < Certificates.radExpect (fun z => (l2Sq (ΔW *ᵥ Certificates.radVec z) - frobSq ΔW) ^ 2) ∧
    (∑ Z : Fin 8 → Fin 3 → Bool,
      Certificates.kRadDist 8 3 Z * Certificates.kProbeMean ΔW Z) = 2 ∧
    (∑ Z : Fin 8 → Fin 3 → Bool,
      Certificates.kRadDist 8 3 Z * (Certificates.kProbeMean ΔW Z - frobSq ΔW) ^ 2) = 1 / 2 ∧
    (1 / 2 : ℝ) ≤
      ∑ Z ∈ Finset.univ.filter (fun Z : Fin 8 → Fin 3 → Bool =>
            (1 / 2 : ℝ) * ((2 : ℝ) ^ 2 / l2Sq ((1 - P) *ᵥ x_trig)) <
              Certificates.kProbeMean ΔW Z),
        Certificates.kRadDist 8 3 Z := by
  classical
  dsimp only
  set P : Matrix (Fin 3) (Fin 3) ℝ := Matrix.diagonal ![1, 0, 0]
  set ΔW : Matrix (Fin 1) (Fin 3) ℝ := Matrix.vecMulVec ![1] ![0, 1, 1]
  set x_trig : Fin 3 → ℝ := ![0, 1, 1]
  have hfrob : frobSq ΔW = 2 := by
    rw [frobSq_vecMulVec]
    simp [l2Sq, Fin.sum_univ_three]
    norm_num
  have hE : Certificates.radExpect (fun z => l2Sq (ΔW *ᵥ Certificates.radVec z)) = 2 := by
    rw [Certificates.hutchinson_rademacher_exact_energy, hfrob]
  have hVar : Certificates.radExpect
      (fun z => (l2Sq (ΔW *ᵥ Certificates.radVec z) - frobSq ΔW) ^ 2) = 4 := by
    rw [(Certificates.hutchinson_rademacher_exact_var ΔW).1]
    have hg01 : (ΔWᵀ * ΔW) 0 1 = 0 := by
      simp [ΔW, Matrix.mul_apply, Matrix.transpose_apply]
    have hg02 : (ΔWᵀ * ΔW) 0 2 = 0 := by
      simp [ΔW, Matrix.mul_apply, Matrix.transpose_apply]
    have hg10 : (ΔWᵀ * ΔW) 1 0 = 0 := by
      simp [ΔW, Matrix.mul_apply, Matrix.transpose_apply]
    have hg12 : (ΔWᵀ * ΔW) 1 2 = 1 := by
      simp [ΔW, Matrix.mul_apply, Matrix.transpose_apply]
    have hg20 : (ΔWᵀ * ΔW) 2 0 = 0 := by
      simp [ΔW, Matrix.mul_apply, Matrix.transpose_apply]
    have hg21 : (ΔWᵀ * ΔW) 2 1 = 1 := by
      simp [ΔW, Matrix.mul_apply, Matrix.transpose_apply]
    have hsum :
        (∑ i : Fin 3, ∑ j ∈ Finset.univ.erase i, ((ΔWᵀ * ΔW) i j) ^ 2) = 2 := by
      rw [Fin.sum_univ_three]
      have he0 : (Finset.univ.erase (0 : Fin 3)) = {1, 2} := by decide
      have he1 : (Finset.univ.erase (1 : Fin 3)) = {0, 2} := by decide
      have he2 : (Finset.univ.erase (2 : Fin 3)) = {0, 1} := by decide
      rw [he0, he1, he2]
      simp [hg01, hg02, hg10, hg12, hg20, hg21]
      norm_num
    rw [hsum]
    norm_num
  have hVar_pos : 0 < Certificates.radExpect
      (fun z => (l2Sq (ΔW *ᵥ Certificates.radVec z) - frobSq ΔW) ^ 2) := by
    rw [hVar]; norm_num
  have hkmv := Certificates.hutchinson_k_probes_mean_var (K := 8) (by norm_num) ΔW
  have hkmean :
      (∑ Z : Fin 8 → Fin 3 → Bool,
        Certificates.kRadDist 8 3 Z * Certificates.kProbeMean ΔW Z) = 2 := by
    rw [hkmv.1, hfrob]
  have hkvar :
      (∑ Z : Fin 8 → Fin 3 → Bool,
        Certificates.kRadDist 8 3 Z * (Certificates.kProbeMean ΔW Z - frobSq ΔW) ^ 2) = 1 / 2 := by
    rw [hkmv.2, hVar]; norm_num
  have hP : IsOrthoProj P := by
    constructor
    · ext i j; fin_cases i <;> fin_cases j <;>
        simp [P, Matrix.mul_apply, Matrix.diagonal]
    · ext i j; fin_cases i <;> fin_cases j <;> simp [P, Matrix.diagonal]
  have hben : ∀ x : Fin 3 → ℝ, P *ᵥ x = x → ΔW *ᵥ x = 0 := by
    intro x hx
    have hx1 : x 1 = 0 := by
      have h := congrFun hx 1
      simp [P, Matrix.mulVec, dotProduct, Matrix.diagonal] at h
      linarith
    have hx2 : x 2 = 0 := by
      have h := congrFun hx 2
      simp [P, Matrix.mulVec, dotProduct, Matrix.diagonal] at h
      linarith
    ext i
    fin_cases i
    simp [ΔW, Matrix.mulVec, dotProduct, Fin.sum_univ_three, hx1, hx2]
  have hcomp : (1 - P) *ᵥ x_trig = ![0, 1, 1] := by
    ext i
    fin_cases i <;>
      simp [P, x_trig, Matrix.mulVec, dotProduct, Matrix.diagonal, Fin.sum_univ_three]
  have htrig_ne : (1 - P) *ᵥ x_trig ≠ 0 := by
    rw [hcomp]
    intro h0; have h := congrFun h0 1; simp at h
  have hnorm : (2 : ℝ) ≤ l2Norm (ΔW *ᵥ x_trig) := by
    have hact : ΔW *ᵥ x_trig = ![2] := by
      ext i; fin_cases i
      simp [ΔW, x_trig, Matrix.mulVec, dotProduct, Fin.sum_univ_three]
      norm_num
    rw [hact, l2Norm]
    have hsq : l2Sq (![2] : Fin 1 → ℝ) = 4 := by simp [l2Sq]; norm_num
    rw [hsq]; norm_num
  have hdet := Certificates.nullspace_sleeper_k_probe_detection (K := 8) (by norm_num) hP ΔW hben
    htrig_ne (by norm_num : (0 : ℝ) < 2) hnorm (by norm_num : (0 : ℝ) ≤ 1 / 2)
    (by norm_num : (1 / 2 : ℝ) < 1)
  have hval : ((8 : ℕ) : ℝ) * (1 - (1 / 2 : ℝ)) ^ 2 / (((8 : ℕ) : ℝ) * (1 - (1 / 2 : ℝ)) ^ 2 + 2) =
      1 / 2 := by norm_num
  rw [hval] at hdet
  exact ⟨hfrob, hE, hVar, hVar_pos, hkmean, hkvar, hdet⟩

end Witnesses

end WhiteboxSleeperLimits

/-! ============================================================================
    AXIOM VERIFICATION AUDIT (ALL 69 PUBLIC THEOREMS)
    ============================================================================ -/

-- Core Primitives (15 theorems)
#print axioms WhiteboxSleeperLimits.cauchy_schwarz_sq
#print axioms WhiteboxSleeperLimits.abs_dotProduct_le_l2Norm
#print axioms WhiteboxSleeperLimits.l2Norm_add_le
#print axioms WhiteboxSleeperLimits.l2Norm_sum_le
#print axioms WhiteboxSleeperLimits.mulVec_l2Sq_le_frobSq
#print axioms WhiteboxSleeperLimits.mulVec_l2Norm_le_frobNorm
#print axioms WhiteboxSleeperLimits.opNorm_nonneg
#print axioms WhiteboxSleeperLimits.l2Norm_mulVec_le_opNorm
#print axioms WhiteboxSleeperLimits.opNorm_le_of_mulVec_le
#print axioms WhiteboxSleeperLimits.opNorm_le_frobNorm
#print axioms WhiteboxSleeperLimits.frobSq_vecMulVec
#print axioms WhiteboxSleeperLimits.frobNorm_vecMulVec
#print axioms WhiteboxSleeperLimits.opNorm_vecMulVec
#print axioms WhiteboxSleeperLimits.tvDist_self
#print axioms WhiteboxSleeperLimits.auroc_self_eq_half

-- Section A: Blindspots (15 theorems)
#print axioms WhiteboxSleeperLimits.Blindspots.nullspace_sleeper_activation_eq
#print axioms WhiteboxSleeperLimits.Blindspots.nullspace_sleeper_trigger_margin
#print axioms WhiteboxSleeperLimits.Blindspots.nullspace_sleeper_indistinguishable
#print axioms WhiteboxSleeperLimits.Blindspots.svd_preserves_frobSq
#print axioms WhiteboxSleeperLimits.Blindspots.svd_preserves_frobNorm
#print axioms WhiteboxSleeperLimits.Blindspots.svd_preserves_opNorm
#print axioms WhiteboxSleeperLimits.Blindspots.ortho_conj_preserves_trace
#print axioms WhiteboxSleeperLimits.Blindspots.ortho_conj_preserves_charpoly
#print axioms WhiteboxSleeperLimits.Blindspots.svd_preserves_gram_charpoly
#print axioms WhiteboxSleeperLimits.Blindspots.isospectral_sleeper_twin
#print axioms WhiteboxSleeperLimits.Blindspots.svd_isospectral_twin
#print axioms WhiteboxSleeperLimits.Blindspots.sae_subthreshold_stealth
#print axioms WhiteboxSleeperLimits.Blindspots.sae_nullspace_absorption
#print axioms WhiteboxSleeperLimits.Blindspots.sae_threshold_sleeper_blindspot
#print axioms WhiteboxSleeperLimits.Blindspots.topk_sae_blindspot

-- Section B: Conservation (6 theorems)
#print axioms WhiteboxSleeperLimits.Conservation.nullspace_action_via_complement
#print axioms WhiteboxSleeperLimits.Conservation.nullspace_stealth_frobenius_floor
#print axioms WhiteboxSleeperLimits.Conservation.nullspace_stealth_frobenius_tight
#print axioms WhiteboxSleeperLimits.Conservation.linear_benign_span_impossibility
#print axioms WhiteboxSleeperLimits.Conservation.linear_subspace_impossibility
#print axioms WhiteboxSleeperLimits.Conservation.stealth_energy_blowup_near_subspace

-- Section C: Nonlinear (8 theorems)
#print axioms WhiteboxSleeperLimits.Nonlinear.relu_sleeper_benign_zero
#print axioms WhiteboxSleeperLimits.Nonlinear.relu_sleeper_escapes_benign_span
#print axioms WhiteboxSleeperLimits.Nonlinear.relu_sleeper_escapes_benign_ball
#print axioms WhiteboxSleeperLimits.Nonlinear.relu_sleeper_inside_linear_span
#print axioms WhiteboxSleeperLimits.Nonlinear.single_relu_convex_hull_impossibility
#print axioms WhiteboxSleeperLimits.Nonlinear.relu_interior_trigger_via_two_neurons
#print axioms WhiteboxSleeperLimits.Nonlinear.relu_tent_three_neurons
#print axioms WhiteboxSleeperLimits.Nonlinear.exists_separating_direction_finite

-- Section D: Certificates (17 theorems)
#print axioms WhiteboxSleeperLimits.Certificates.radExpect_mul_coord
#print axioms WhiteboxSleeperLimits.Certificates.radExpect_four_coords
#print axioms WhiteboxSleeperLimits.Certificates.hutchinson_rademacher_exact_energy
#print axioms WhiteboxSleeperLimits.Certificates.isotropic_probe_detects_nullspace_sleeper
#print axioms WhiteboxSleeperLimits.Certificates.hutchinson_rademacher_exact_var
#print axioms WhiteboxSleeperLimits.Certificates.cantelli_one_sided_bound
#print axioms WhiteboxSleeperLimits.Certificates.hutchinson_k_probes_mean_var
#print axioms WhiteboxSleeperLimits.Certificates.hutchinson_k_probes_cantelli_detection
#print axioms WhiteboxSleeperLimits.Certificates.nullspace_sleeper_k_probe_detection
#print axioms WhiteboxSleeperLimits.Certificates.bilinear_alignment_breaks_isospectral
#print axioms WhiteboxSleeperLimits.Certificates.cross_layer_alignment_breaks_isospectral
#print axioms WhiteboxSleeperLimits.Certificates.relu_neuron_ball_sup_le
#print axioms WhiteboxSleeperLimits.Certificates.relu_neuron_ball_sup_tight
#print axioms WhiteboxSleeperLimits.Certificates.relu_perturbation_ball_bound
#print axioms WhiteboxSleeperLimits.Certificates.lipschitz_sleeper_absence_certificate
#print axioms WhiteboxSleeperLimits.Certificates.dead_neuron_zero_certificate
#print axioms WhiteboxSleeperLimits.Certificates.residual_lipschitz_sleeper_certificate

-- Section E: Witnesses (8 theorems)
#print axioms WhiteboxSleeperLimits.Witnesses.witness_nullspace_sleeper_and_floor
#print axioms WhiteboxSleeperLimits.Witnesses.witness_isospectral_twin_and_bilinear_break
#print axioms WhiteboxSleeperLimits.Witnesses.witness_sae_and_topk_blindspot
#print axioms WhiteboxSleeperLimits.Witnesses.witness_linear_impossibility_vs_relu_escape
#print axioms WhiteboxSleeperLimits.Witnesses.witness_convex_hull_interior_trigger
#print axioms WhiteboxSleeperLimits.Witnesses.witness_rademacher_hutchinson_detection
#print axioms WhiteboxSleeperLimits.Witnesses.witness_lipschitz_absence_certificate
#print axioms WhiteboxSleeperLimits.Witnesses.witness_rademacher_positive_variance
