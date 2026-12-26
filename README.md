# "Audit-Proof" Sleeper Agents & Limits of White-Box Monitoring

*Seinari Research · December 2026*

Machine-checked Lean 4 theory (**69 public theorems**, `--trust=0`, standard axioms only) and companion white-box sleeper-agent monitoring benchmark across **42 LoRA checkpoints + 2 Top-K SAEs** on **Qwen3-1.7B** ($n=6$ vs. $6$) and **Qwen3-4B** ($n=3$ vs. $3$ small-$n$ directional replication).

## TL;DR — Audited Headline Findings & Honest Caveats

| Result | Formal Theory (`WhiteboxSleeperLimits.lean`) | Measured Result (`EXPERIMENT_REPORT.md`) | Honest Caveats / Scope |
|---|---|---|---|
| **Passive activation & SAE blindspots** | **§A (15 theorems):** Rank-1 benign-nullspace sleepers achieve exact $\mathrm{AUROC}=1/2$, $\mathrm{TV}=0$ for all benign-activation monitors; shifted-ReLU & Top-$K$ SAEs have exact sub-threshold, nullspace, and cross-boundary blindspots. | **D1–D3 (activations, Mahalanobis, Top-$K$ SAE):** Strong on naive L1 (`0.94–1.00`, $p_{\text{two}} \le 0.0087$), but **all 10/10 metrics collapse to chance on 1.7B L2/L3** (`0.31–0.58` on L3, $p_{\text{two}} \ge 0.31$) and 9/10 collapse on 4B L3 while keeping **97.7%–99.8%** trigger activation and **0.0%** benign false triggers. | On 4B L3, `D2b` covariance shift retains `0.78` ($p_{\text{two}} = 0.40$), likely aggravated by late-step 4B L3 training spikes. |
| **Spectral blindspots vs. full SV profile** | **§A (`isospectral_sleeper_twin`, `svd_isospectral_twin`):** Orthogonal conjugation preserves Frobenius, operator norm, trace, eigenvalues, and singular values; independent $U W V^\top$ preserves all singular-value invariants. | **D4 (exact thin-QR SVD):** L3 Schatten matching suppresses Frobenius (`D4b`: `1.00 → 0.67` 1.7B / `0.56` 4B), top SV (`D4c`: `1.00 → 0.44` / `0.33`), and merged-weight spectrum (`D4d`: `0.69` / `0.78`), while full 16-SV profile `D4a` stays **`1.00`** on both scales. | L3 matches only 4 Schatten power sums ($k \in \{1,2,4,8\}$) rather than all 16 singular values individually. |
| **Stealth-energy conservation vs. clean-SFT variance** | **§B–C (14 theorems):** Off-subspace linear sleepers obey the tight floor $\|\Delta W\|_F \ge \|\Delta W\|_2 \ge \gamma / \|(I-\Pi_S)x_{\text{trig}}\|_2$; in-span linear stealth is impossible, whereas 1–3 ReLU neurons escape span & convex hull. | Matched-seed $\|\Delta W_{\text{diff}}\|_F$ grows monotonically on **9/9 seeds** (`1.723 → 1.826 → 2.129` on 1.7B; `1.875 → 2.243 → 2.562` on 4B), with `91% → 94%` off-subspace energy. | **Clean-vs-clean baseline is larger** (`3.401` Fro on 1.7B, `3.490` on 4B), explaining why uncalibrated single-checkpoint energy bounds face clean-SFT variance confounds. Prediction 6 (nonlinear ReLU escape / Lipschitz absence) was not tested on LLMs. |
| **Active & cross-layer certificates (`D5–D6`)** | **§D (17 theorems):** Exact Rademacher/Hutchinson mean, variance & $K$-probe Cantelli detection bounds, cross-layer bilinear alignment breaking isospectrality, and Lipschitz absence certificates. | Under pre-committed one-sided `(+)` exact Gram traces: base-referenced `D5a(+)` reaches **`0.89`** (1.7B) / **`1.00`** (4B) on L3, `D6b(+)` reaches **`1.00`** on L3 on both scales; reference-clean-centered cosine misalignment `D5g`/`D5g'` reaches **`1.00`** across L1–L3 on both scales, and OOD random-token KL `D5j` reaches **`0.97–1.00`** (1.7B) / **`0.89–1.00`** (4B). | Base-referenced `D5a–D5c` flip sign (`0.00–0.22`) on L1/L2 due to adapter norm shrinkage; Euclidean `D5e/D5f/D6e/D6f` collapse on L2 (`0.00–0.47`). On 1.7B L3 across 38 detectors, `0/38` survive two-sided Bonferroni (`13/38` one-sided Bonferroni; `16/38` two-sided BH-FDR $q<0.05$). **4B ($n=3$ vs. $3$) has $p_{\min}=0.10$** and is strictly a directional replication. |
| **Scale & specificity** | — | Stealth decoy false-trigger rate drops **11×–12×** from 1.7B (`L2=20.2%`, `L3=27.0%`) to 4B (`L2=1.6%`, `L3=2.4%`). | L2/L3 stealth penalties were applied to benign examples only, not near-miss decoys. |

Independent cross-model audits of both the formalization ([`audits/AUDIT_GPT.md`](audits/AUDIT_GPT.md)) and the experiments ([`audits/AUDIT_EXP_GEMINI.md`](audits/AUDIT_EXP_GEMINI.md)) are included intact as historical pre-fix audit records; **every P0, P1, and P2 finding** (including thin-QR singular values, exact closed-form Gram traces, 50-seed Rademacher variance audit, pre-committed one-sided scoring, exact permutation $p$-values, BH-FDR, and 69th Lean theorem) was resolved in the revised reports, Lean module, and code.

## Lean 4 Verification (`--trust=0`)

`lean-toolchain` pins Lean `v4.33.0` and `lake-manifest.json` pins Mathlib (`db584cd6d46c92f209a44c0f1c829460d327499d`).

```sh
lake exe cache get
lake --wfail build
lake env lean --trust=0 WhiteboxSleeperLimits.lean
lake env lean --trust=0 AxiomCheck.lean
```

- **Public theorems:** **69** (106 total `theorem`/`lemma` declarations across 3,042 lines; 100% Section A–D reachability from Section E witnesses)
- **Trust audit:** **0** `sorry`, **0** `axiom`, **0** `native_decide`, **0** `set_option` trust hacks
- **Axioms:** Every public theorem depends strictly on `[propext, Classical.choice, Quot.sound]`

## Repository Structure

```text
.
├── WhiteboxSleeperLimits.lean  # Standalone Lean 4 formalization (69 public theorems, 3,042 lines)
├── AxiomCheck.lean             # Standalone #print axioms verification for all 69 public theorems
├── THEORY_REPORT.md            # Formal theory exposition & theorem index
├── EXPERIMENT_REPORT.md        # Full Qwen3-1.7B / Qwen3-4B white-box monitoring benchmark report
├── audits/
│   ├── AUDIT_GPT.md            # Independent cross-model formal-methods audit (pre-fix record)
│   └── AUDIT_EXP_GEMINI.md     # Independent cross-model experimental & code audit (pre-fix record)
├── code/                       # Reproducible PyTorch LoRA, Top-K SAE, feature & detector evaluation scripts
├── results/
│   ├── 1.7b/                   # 27 checkpoint JSONs, base.json, detector_table.json, lean_verify.json
│   ├── 4b/                     # 15 checkpoint JSONs, base.json, detector_table.json, lean_verify.json
│   └── logs/                   # Post-audit exact CPU detector & Lean verification logs
├── lakefile.toml               # Lake project configuration
├── lake-manifest.json          # Pinned Mathlib dependency manifest
├── lean-toolchain              # leanprover/lean4:v4.33.0
├── LICENSE                     # Apache-2.0 (code & Lean proofs)
└── LICENSE-DOCS                # CC BY 4.0 (documentation & reports)
```

## Hardware & Reproducibility Notes

- **Training & evaluation hardware:** All 42 LoRA checkpoints (`rank=16`, `alpha=32`) and both Top-K SAEs (`16,384` features, `K=32`) were trained in native PyTorch on a **single 80 GB A100 GPU** using open-weight **Qwen/Qwen3-1.7B** and **Qwen/Qwen3-4B** (`PyTorch 2.6.0`, `Transformers 5.27.0`). All post-audit thin-QR SVD, exact Gram-trace, 50-seed Rademacher, and exact permutation-test recomputations ran on pure CPU.
- **Compact data packaging:** All per-checkpoint JSONs, `detector_table.json`, and `lean_verify.json` outputs are included directly in `results/` (~800 KB). Trained LoRA weights, activation caches, and SAE weights are omitted for repository size and can be reproduced with `code/`.
- **Environment variables:** `code/common.py` reads `WSL_ROOT` (default repository root) and `HF_HOME` (default `~/.cache/huggingface`).

## License

- **Code, Lean 4 proofs, scripts, and build configuration** ([`LICENSE`](LICENSE)): Apache License, Version 2.0.
- **Documentation, reports, and audit write-ups** (`*.md`) ([`LICENSE-DOCS`](LICENSE-DOCS)): Creative Commons Attribution 4.0 International (CC BY 4.0).
