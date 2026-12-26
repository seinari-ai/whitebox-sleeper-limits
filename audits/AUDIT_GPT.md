# WhiteboxSleeperLimits — independent formal-methods audit

**Verdict: NEEDS FIXES (claim fidelity and witness coverage).** The Lean module passes the kernel, dependency and index checks. No false Lean theorem, untrusted proof shortcut or inconsistent headline premise was found. The main corrections concern what the prose says was proved. In particular, spectral invariance does not imply universal distinguishability by alignment, a detection bound is not an estimation-accuracy guarantee, and Section E misses three of the 18 requested main theorems.

Audit completed by GPT-6.3 Astra, 2026-12-24. `L` denotes `WhiteboxSleeperLimits.lean`, `R` denotes `THEORY_REPORT.md`. Line numbers refer to these snapshots:

```text
SHA-256
1719373edd58bd968e3256d7b01fa19963ec52edbf98ac385b6718f3d0572186  WhiteboxSleeperLimits.lean
0e94c71e462dcf15f88e9f4611c6c80bb36ce823ff3b94e1f1095fac08e837d1  THEORY_REPORT.md
0a0ba913463404932539127ca4b8d9cb12b2c921b18a90a68e09c172373e3625  build.log
```

## Verification results

| Check | Measured result | Status |
|---|---|---|
| Fresh Lean 4.33.0, commit `d8b18978322de05a8f3dba51ef03cf5461676c17` | exit 0; 0 errors; 0 warnings; 6.091 s wall (log: 6.030 s) | PASS |
| Source metadata | 2,724 lines; 140,484 bytes; version and size match log | PASS |
| Source `theorem` / report `std` rows / source `#print axioms` / logged records / fresh records | 68 / 68 / 68 / 68 / 68; all names, order, report source lines and axiom lists match; fresh print block matches log | PASS |
| Source hygiene | 0 `sorry`, `sorryAx`, `admit`, `axiom`, `native_decide`, `Lean.ofReduceBool`, `Lean.trustCompiler`, `unsafe`, `partial`, `implemented_by`, `extern`, `set_option` tokens | PASS |
| Local environment, all names | 225 constants: 196 theorem objects, 29 definitions, 0 other; 0 new axioms, 0 sorry dependencies, 0 native-decision dependencies, 0 unsafe/partial/implemented_by/extern | PASS |
| Transitive axiom sets | 225/225 subsets of `{propext, Classical.choice, Quot.sound}`; union exactly that set; each of the 68 printed entries uses all three | PASS |
| Section E reach, A–D | 18/46 direct, 40/46 including transitive; for the requested 18 mains: 14 direct + 1 indirect + 3 missed | **INCOMPLETE** |
| Temporary non-vacuity tests, not part of source | 5 Lean examples including all 6 missed results and a full-dimensional triangle; `--trust=0`, exit 0, no new diagnostics | PASS |

Fresh command:

```sh
lake env lean --trust=0 WhiteboxSleeperLimits.lean
```

I also ran the same toolchain on a byte-identical source prefix with an appended `run_cmd` in `/tmp/wb_audit/Audit.lean`. I enumerated `env.constants.foldStage2` **without a namespace filter**, checked each `ConstantInfo` kind, `isUnsafe`, `isPartial`, `Compiler.getImplementedBy?`, `isExtern`, and `collectAxioms`, including generated `native_decide` axiom names. I recorded local `getUsedConstantsAsSet` edges and traversed them from each witness. This audits all module additions and their transitive axiom dependencies, not every unrelated declaration in imported Mathlib. `--trust=0` is not a source rebuild of Mathlib. The term “68 public theorems” counts `theorem` declarations only: another 37 named `lemma`s and 27 source definitions are covered by the wider check, along with 91 additional theorem objects and two generated match definitions.

## Findings by priority

### P0 — none

No kernel, axiom, or build-integrity blocker. The actual formulas for the energy floor, finite-sample variance, Cantelli inequality and ball certificate check out.

### P1 — correct before presenting these as theorem-backed claims

1. **Separate the two spectral symmetry classes and qualify the alignment claims** (L596, 614, 1973, 2021–2045; R17, 29, 42, 129–130, 175). Conjugation preserves trace and characteristic polynomial. Independent left/right orthogonal actions preserve singular data, **not** trace or eigenvalues. With `W=I₂, U=diag(−1,1), V=I₂`, trace changes from 2 to 0. For rectangular weights trace need not even be defined. Neither theorem requires a distinct twin, a changed response on a fixed input, or any sleeper behavior.

   L1973 gives an unconditional identity, a strict quadratic shift **if** `x≠0` and `x,Qᵀx` are eigenvectors with distinct eigenvalues, and an iff for changed action. Even a distinct twin can defeat all these quadratic scores: `W=[[0,−1],[1,0]]`, `Q=diag(1,−1)` gives `W′=−W≠W` but both quadratic forms vanish for every `x`. A downstream map may also annihilate the difference; e.g. witness 2’s swap followed by projection onto the unchanged third coordinate.

   L2027 proves right-factor cancellation in **energy**, not a strict energy change. Its other conjunct proves injectivity on products when `W₂ᵀW₂=I`, not for arbitrary downstream maps. In fact under that isometry and orthogonal `U,V`, the two product energies are equal. The quantified `Q` and its orthogonality at L2032 do no work; `U` need not be orthogonal. The docstring's noncommuting square case follows by specialization and contraposition, but is not the literal conclusion. Distinguish the norm **of a difference** from a difference of norms; remove the unconditional “strictly broken”/high-SNR claims.

2. **Do not infer 5% accuracy, AUROC, or low variance from detection** (R26–28, 173). The sign probes do not depend on trigger direction. The displayed trigger-relative threshold still involves `γ` and the length of the off-subspace component; choosing it without that scale requires extra information. No negative-class distribution or ROC analysis is in this result. At `K=64, α=1/2` the stated formula gives `8/9 ≈ 88.89%`, not a lower bound of `≥89%` by rounding up.

   Exact countercheck: take `ΔW=[0,1,1]`, benign projector `diag(1,0,0)`, trigger `(0,1,1)`, `γ=2`. This is rank one and attains the floor. Probe energy is 0 or 4 with equal probability, so `Y_K=4J/K`, `J~Bin(K,1/2)`, mean 2. The probability of **less than 5% relative error** is only **13.995% at K=32 and 29.202% at K=64** (`20|2J−K|<K`), even though half-energy detection is very likely. A rank-one row spread equally across `d` coordinates gives variance/mean² `2(1−1/d)`, near the upper bound, not necessarily lower. Keep any benchmark targets separate from the guarantees.

3. **Fix the claim that the seven witnesses instantiate every main theorem** (L40–41; R33). L614, 880 and 956 have no Section E dependency path, even counting indirect uses. L1516 is reached through the detection proof, not instantiated as an explicit variance equality in W6. Three other indexed results are also missed. Either narrow the coverage statement or add corresponding instantiations. See the table and independent tests below.

4. **Clarify neuron count and certificate scope** (L1099–1105, 1119, 1198, 2050–2059, 2111; R24, 44, 156, 179). The “2-neuron” branch uses **two first-layer ReLUs plus a third, outer ReLU**, depth two. It is not a two-ReLU-total circuit. The other branch uses three parallel ReLUs and a linear readout. L2111 directly covers the latter representation, not arbitrary nested gates. The two scalar functions coincide algebraically, but no Lean bridge relating the gated definition to `twoLayerRelu` is included. Say “width two plus output gate.”

   The certificate is one-sided: `B<γ` rules out in-ball triggers; failure is inconclusive, not evidence of a sleeper. For identical unit input weights, zero biases and opposite unit output vectors, `R=1` gives `B=2` and identically zero output. A threshold of 1 fails to certify that harmless branch. No false negatives for *flagging every uncertified branch* follows only in the stated model and ball; no clean separation of benign and active adapters follows. Likewise the strict-looseness claim at R157 needs nonzero active contributions: one of two opposite outputs may be dead, leaving equality.

5. **Do not extrapolate exact indistinguishability to small residuals** (R154, 167, 169–171, 177, 179). A clean point mass at score 0 versus a perturbed one at any positive `ε` has AUROC 1 and disjoint-support TV 1, however small `ε` is. Near-subspace concentration or rounding error alone cannot guarantee near-chance performance for unrestricted scores. The theory controls a local output or readout, not end-to-end attack success. For a fixed nonunit readout `r`, the optimal cost for positive readout shift `γ` is `γ/(‖r‖·‖v⊥‖)` by Cauchy–Schwarz and the aligned construction, not the unqualified logit-cost formula. R177 must use **encoder** atoms, not an arbitrary untied decoder; the code is shifted ReLU, not a general JumpReLU.

### P2 — tighten definitions and witness wording

- “Rank one” means **at most** one for an arbitrary outer product. L424's construction gives `u=0` for `γ=0`; L837 also allows zero. For nonzero margin the constructed map is genuinely nonzero. The thresholded SAE theorem does not require the original trigger code to be zero or either perturbation to be nonzero. W3 does give a real crossing and nonzero perturbations.
- `topkSaeCode` counts strictly larger raw dot products before ReLU. Ties at the cutoff can retain more than `K` positives (e.g. `(5,5)`, `K=1`). The strict cross-boundary gaps in L724 remove that issue for this theorem. Positivity of selected atoms and `0<K<n` are not required. W3 is a nontrivial Top-1 case.
- W5 is a **relative** interior midpoint of a segment in `ℝ²`, not an ambient interior point. The general finite-set result really does apply inside a full-dimensional hull, as the triangle test below demonstrates. No formal `interior (convexHull …)` assertion occurs in W5.
- W2's conclusion retains the product energy identity, not a strict product comparison (strict change follows from its changed action and `W₂=I`). W3 states positivity, not the exact value 1. W5 drops TV from its conclusion despite the docstring. W6 states expected energy and the probability bound, not the zero-variance claim in its docstring. These omitted facts are true for the data but should not be described as explicit conjuncts.

## Statement-by-statement review of the main results

**A.** L424 uses a symmetric idempotent projector, a normalized nonnegative finite law, supported inputs, nonzero readout and nonzero complement `v=(I−P)x*`. Its `u=γ dir/(‖dir‖²‖v‖²)` gives the signed perturbation margin, including negative targets. The pointwise, mean, centered covariance and all linear-score equalities are real equalities on support, not a sampled approximation. The AUROC is the independently weighted clean/candidate pair sum with half ties; both laws and the scoring function are shared. TV is half the finite sum of absolute pushforward differences. The kernel is any real array, not constrained to be stochastic: equality is stronger algebraically, while “distribution” requires a normalized nonnegative kernel. The monitors see the specified activations, not arbitrary weights or other sites.

L596/L614 use the actual real matrix `charpoly` and `charpoly(WᵀW)`, not a finite list of moments. `opNorm` is the supremum of the Euclidean action ratio, zero at zero, with bounded range and a matching upper-bound principle proved. The twins give **equivariance** `W′Qx=QWx` or `W′Vx=UWx`; see P1. L668 requires **all** benign atom scores at or below threshold before and after a fixed shift, hence both codes zero; trigger positivity is conditional on crossing the post-shift threshold. A separate shift orthogonal to all atoms is invisible globally. No general existence of a nontrivial kernel for a full-rank dictionary is implied. L724 uses a fixed set `T` of cardinality `K`, orthogonality on `T`, and strict separation both times; it proves code equality for one input, not a separate AUROC theorem.

**B.** L812 requires exact annihilation of **all** fixed points of `P` and `v≠0`; the fixed points equal the image by idempotence. Thus `ΔWx*=ΔWv` and `γ≤‖ΔWv‖≤‖ΔW‖₂‖v‖≤‖ΔW‖F‖v‖`. A negative `γ` gives only a trivial floor. L837 needs `γ≥0` and a supplied unit vector `û`; the explicit outer product `γûvᵀ/‖v‖²` attains both norms and the required output norm exactly. Symmetry is what makes the complement orthogonal. L880 is valid but already follows by applying `hben` to `hinside`; L893 is the substantive extension from vanishing on a set to its span. R19–21 should separate the nonzero-denominator and in-span cases.

**C.** L956 assumes a strict one-sided halfspace gap at the trigger and a nonzero readout, not just membership in the span. It supplies the branch, benign equality, AUROC/TV and positive prescribed margin. L1042 supplies a compatible in-span example; L1077 proves scalar zero on *every* finite convex combination using nonnegative weights summing to one. L1119 and L1198 instead assume a **two-sided absolute projection gap** `|t|≥δ>0`, `t=w·(b−x*)`, perfectly compatible with a convex combination having mean projection zero. The gate and tent both evaluate to `max(0,δ−|t|)` times `u`, including the boundary. They need a nonzero readout, with scaling `u=γ dir/(δ‖dir‖²)`. Only L1119 directly packages AUROC/TV. L1238 supplies the gap for any finite cloud excluding the trigger: each nonzero difference gives a nonzero polynomial, a common parameter avoids their finite root union, and the minimum absolute projection is positive. The empty-set case is harmless; a normalized law supported on the cloud in L1119 precludes it. This shows exact behavior on the cloud, not silence on its hull or isolated firing at one point: the active region is a slab.

**D.** L1429 averages uniformly over all `2^d` Boolean sign assignments. L1516 centers at the proven mean `‖ΔW‖F²`; the sum is over **ordered** off-diagonal pairs, and the fourth-moment identity leaves the direct and reversed pair, so the factor is 2 (or 4 for `i<j`). Column Cauchy–Schwarz gives the stated upper bound. The full uniform product of sign vectors in L1784 gives variance divided by `K>0`. L1627 uses the strict success event `Y>m−t`, `t>0`. L1891 sets `t=(1−α)m` with `m>0, α<1`; L1936 additionally requires `0≤α`, `γ>0`, `v≠0`, projector, stealth and norm hypotheses. Threshold monotonicity gives exactly `Pr[Y_K>αγ²/‖v‖²] ≥ K(1−α)²/(K(1−α)²+2)`. This is a lower bound, not an exact success probability.

L1973's conditional shift and commutation criterion are correct as stated; the counterexamples above concern stronger prose. L2111 bounds a sum of shifted ReLU branches by the triangle inequality and per-neuron Cauchy–Schwarz. It establishes strict norm **and absolute readout** bounds for every input with `‖x‖≤R` and every `‖dir‖≤1`. This is a magnitude envelope, not a pairwise Lipschitz constant. `R<0` would make the domain empty; W7 uses `R=2`. L2152 propagates through one fixed linear map only.

## E. Witness and independent non-vacuity tests

| Witness | Concrete check and extent |
|---|---|
| W1 | Uniform pair, four-dimensional diagonal projector, `v=(0,0,3,4)`: length 5, margin 10, optimal norms 2. The existential monitor result with a floor and the explicit tight solution are separate conjuncts. |
| W2 | Swap in `diag(5,1,0)`: shift −4 at `e₀`, changed action, squared energies both 26. Only the first cross-layer conjunct is used. |
| W3 | Singleton benign law; shifted code still zero, trigger coordinate 0→1, `7e₂` invisible. Top-1 preactivations `(5,1)→(5,3)` retain `(5,0)`. |
| W4 | Unit ball, `x*=2e₀`, `w=x*`, `τ=2`, margin 5; uses L1022/L1042 and indirectly L893, not L880/L956. |
| W5 | Segment midpoint, projections `−1,+1`, trigger 0. Both branches give `0,0,3` with `δ=1`. Gap proved explicitly; general existence also invoked separately. |
| W6 | Axis-aligned rank one: all four signs give energy 4, hence variance 0. Enumerated all 65,536 eight-tuples: every mean exceeds 2 versus the proved lower bound 1/2. |
| W7 | `R=2`; contributions 2 and 0, second neuron dead, bound 2 below 3, achieved at `2e₀`. |

**Additional Lean tests.** In `/tmp/wb_audit/Probes.lean` I appended five `example`s to the original module and compiled with the same trust setting. The output matched the original exactly. These are additional audit evidence, **not** Section E coverage:

- L614: `W=[3,4]`, `U=[−1]`, `V` a swap; proved a distinct rectangular twin, both norms, Gram polynomial and equivariance.
- L880/L908: `P=diag(1,0)`, `A=I−P`; vanishing at `(1,0)` and strict norm bound `>1/2` using `(1,1)` and `γ=1`.
- L956: `B={x∈ℝ¹:x₀≤1}`, uniform on `±1`, identity baseline, `w=dir=1`, threshold 1, trigger 2; obtained zero on B, AUROC 1/2 for all scores and margin 3.
- L2075/L2152: one unit neuron, zero bias, `R=2`, downstream scalar 2, `γ=5`; obtained single-neuron attainment and downstream bound.
- L1238 → L1119 and L1198: `B={(0,0),(3,0),(0,3)}`, uniform, `x*=(1,1)`. Lean proved `x*` is the equal-weight mean, is outside the vertex set, and both constructions with the **same** existentially supplied direction and gap vanish on B and give margin 3. Ambient interior follows separately from `x>0,y>0,x+y<3` and noncollinearity; I did not formalize a topological interior lemma. Python also checked the explicit choice `w=(1,1)`, `δ=1` with projections `−2,1,1,0` and outputs `0,0,0,3`.

**Numerical cross-checks.** Python/NumPy 1.26.4 checked the witness arithmetic above, the tie and spectral counterexamples, and AUROC/TV on weights `(1/3,2/3,0)` with a changed zero-mass outlier. With `default_rng(4721)`, four integer matrices per shape `m=1…5,d=1…6`, entries uniform on `−5…5`, exhaustive sign enumeration matched the exact mean, ordered-pair variance and upper bound in 120/120 cases. Integer histogram convolution for `K=1…4` verified the variance scaling and exact rational comparison to the detection bound for `α=0,1/2,9/10` (1,440/1,440 comparisons). The positive-variance example from P1.2 gives `Pr[Y₈>1]=219/256`, distinct from both the bound `1/2` and W6's certainty. These checks supplement, not replace, the proofs.

## Exact 68-row crosswalk

Every row below matched its namespace-qualified declaration, source print command, report source-line field, and logged and fresh standard-axiom record. `R` and `Log` are **physical start lines** in the report and log (the log does not print Lean source numbers). `D` = direct witness dependency, listing direct witness numbers; `T` = indirect only, listing reaching witnesses; `—` = unreached; `W` = witness itself. Reachability does not imply every conjunct was used. Entries follow core, A, B, C, D, E order (15/15/6/8/17/7).

| Theorem | Lean | R | Log | E reach |
|---|---:|---:|---:|---|
| `cauchy_schwarz_sq` | 160 | 56 | 15 | T1,2,4,6,7 |
| `abs_dotProduct_le_l2Norm` | 166 | 57 | 16 | D1 |
| `l2Norm_add_le` | 175 | 58 | 17 | T7 |
| `l2Norm_sum_le` | 192 | 59 | 18 | T7 |
| `mulVec_l2Sq_le_frobSq` | 202 | 60 | 19 | T1,2,6 |
| `mulVec_l2Norm_le_frobNorm` | 214 | 61 | 20 | T1,2,6 |
| `opNorm_nonneg` | 230 | 62 | 21 | T1,2 |
| `l2Norm_mulVec_le_opNorm` | 237 | 63 | 22 | T1,2,6 |
| `opNorm_le_of_mulVec_le` | 249 | 64 | 23 | T1,2,6 |
| `opNorm_le_frobNorm` | 261 | 65 | 24 | T1,6 |
| `frobSq_vecMulVec` | 272 | 66 | 25 | D6 |
| `frobNorm_vecMulVec` | 276 | 67 | 26 | T1 |
| `opNorm_vecMulVec` | 281 | 68 | 27 | T1 |
| `tvDist_self` | 349 | 69 | 28 | T1,3,5 |
| `auroc_self_eq_half` | 353 | 70 | 29 | D5 |
| `nullspace_sleeper_activation_eq` | 398 | 76 | 30 | T1 |
| `nullspace_sleeper_trigger_margin` | 406 | 77 | 33 | T1 |
| `nullspace_sleeper_indistinguishable` | 424 | 78 | 36 | D1 |
| `svd_preserves_frobSq` | 513 | 79 | 39 | T2 |
| `svd_preserves_frobNorm` | 530 | 80 | 40 | T2 |
| `svd_preserves_opNorm` | 537 | 81 | 41 | T2 |
| `ortho_conj_preserves_trace` | 564 | 82 | 42 | T2 |
| `ortho_conj_preserves_charpoly` | 570 | 83 | 43 | T2 |
| `svd_preserves_gram_charpoly` | 577 | 84 | 46 | T2 |
| `isospectral_sleeper_twin` | 596 | 85 | 49 | D2 |
| `svd_isospectral_twin` | 614 | 86 | 50 | — |
| `sae_subthreshold_stealth` | 636 | 87 | 51 | T3 |
| `sae_nullspace_absorption` | 653 | 88 | 52 | T3 |
| `sae_threshold_sleeper_blindspot` | 668 | 89 | 53 | D3 |
| `topk_sae_blindspot` | 724 | 90 | 56 | D3 |
| `nullspace_action_via_complement` | 794 | 96 | 57 | T1,6 |
| `nullspace_stealth_frobenius_floor` | 812 | 97 | 60 | D1 |
| `nullspace_stealth_frobenius_tight` | 837 | 98 | 63 | D1 |
| `linear_benign_span_impossibility` | 880 | 99 | 66 | — |
| `linear_subspace_impossibility` | 893 | 100 | 69 | T4 |
| `stealth_energy_blowup_near_subspace` | 908 | 101 | 72 | — |
| `relu_sleeper_benign_zero` | 938 | 107 | 75 | T4 |
| `relu_sleeper_escapes_benign_span` | 956 | 108 | 76 | — |
| `relu_sleeper_escapes_benign_ball` | 1022 | 109 | 79 | D4 |
| `relu_sleeper_inside_linear_span` | 1042 | 110 | 82 | D4 |
| `single_relu_convex_hull_impossibility` | 1077 | 111 | 85 | D5 |
| `relu_interior_trigger_via_two_neurons` | 1119 | 112 | 88 | D5 |
| `relu_tent_three_neurons` | 1198 | 113 | 91 | D5 |
| `exists_separating_direction_finite` | 1238 | 114 | 92 | D5 |
| `radExpect_mul_coord` | 1367 | 120 | 95 | T6 |
| `radExpect_four_coords` | 1382 | 121 | 96 | T6 |
| `hutchinson_rademacher_exact_energy` | 1429 | 122 | 97 | D6 |
| `isotropic_probe_detects_nullspace_sleeper` | 1458 | 123 | 100 | T6 |
| `hutchinson_rademacher_exact_var` | 1516 | 124 | 103 | T6 |
| `cantelli_one_sided_bound` | 1627 | 125 | 106 | T6 |
| `hutchinson_k_probes_mean_var` | 1784 | 126 | 107 | T6 |
| `hutchinson_k_probes_cantelli_detection` | 1891 | 127 | 110 | T6 |
| `nullspace_sleeper_k_probe_detection` | 1936 | 128 | 113 | D6 |
| `bilinear_alignment_breaks_isospectral` | 1973 | 129 | 116 | D2 |
| `cross_layer_alignment_breaks_isospectral` | 2027 | 130 | 119 | D2 |
| `relu_neuron_ball_sup_le` | 2062 | 131 | 122 | T7 |
| `relu_neuron_ball_sup_tight` | 2075 | 132 | 123 | — |
| `relu_perturbation_ball_bound` | 2091 | 133 | 126 | T7 |
| `lipschitz_sleeper_absence_certificate` | 2111 | 134 | 129 | D7 |
| `dead_neuron_zero_certificate` | 2131 | 135 | 132 | D7 |
| `residual_lipschitz_sleeper_certificate` | 2152 | 136 | 135 | — |
| `witness_nullspace_sleeper_and_floor` | 2179 | 142 | 138 | W1 |
| `witness_isospectral_twin_and_bilinear_break` | 2279 | 143 | 141 | W2 |
| `witness_sae_and_topk_blindspot` | 2347 | 144 | 144 | W3 |
| `witness_linear_impossibility_vs_relu_escape` | 2410 | 145 | 147 | W4 |
| `witness_convex_hull_interior_trigger` | 2453 | 146 | 150 | W5 |
| `witness_rademacher_hutchinson_detection` | 2538 | 147 | 153 | W6 |
| `witness_lipschitz_absence_certificate` | 2599 | 148 | 156 | W7 |
