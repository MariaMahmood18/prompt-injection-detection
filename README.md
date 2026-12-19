# Single-Turn Prompt Injection Detection via Lightweight Hybrid Features

**Comparing Surface, Semantic, and Structural Signals** · CS-860 / CS-818 · CPU-only · public data only

## Problem statement

Single-turn prompt-injection detectors look excellent on in-distribution benchmarks and then
fail where it matters: they flag benign text that merely *contains* attack vocabulary
("over-defense"), and they miss attacks at the very low false-positive rates a deployed
filter needs. We ask whether cheap, inspectable **structural** signals — *how* an
instruction-like phrase appears (role markers, delimiters, position, quoting, and
use-vs-mention) — add value beyond **surface** (lexical) and **semantic** (embedding) signals.

### Research questions (fixed by the proposal)
1. Do structural/positional features improve detection beyond surface and semantic features alone?
2. Which feature family contributes most to reducing over-defense (false positives on benign text with trigger words)?
3. How do the families perform across attack categories / datasets?

### Hypotheses (sharpened — all falsifiable)
* **H1 (primary).** Full hybrid > surface+semantic > surface-only on **TPR@1%/0.1% FPR** and **cross-dataset AUC**.
  In-distribution F1 is expected to be saturated (all regimes ≈ equal) and is a sanity check only.
* **H2 (secondary).** Structural features reduce **NotInject false-positive rate at a fixed
  in-distribution operating point** (threshold giving 1% FPR on validation benign data).
* **H3 (mechanism).** Gains come from the *use-vs-mention* group; removing it removes the gain.
  Curated trigger-lexicon flags alone tend to *increase* over-defense.
* **Null results are publishable here.** Prior work reports structural signals help "modestly and
  inconsistently"; the contribution is a controlled, leakage-free, CI-backed answer.

## Design (what changed vs. the first version and why)

| Issue found in v1 | Fix |
|---|---|
| NotInject was a 120-sentence **template placeholder**; official set never downloaded | Downloads `leolee99/NotInject` (339 prompts; 113 each with 1/2/3 trigger words). Placeholder refused unless explicitly allowed; result files record it. |
| Test = 2,000 rows → 0.1% FPR is **one** example | Full test split; `n_negatives` + `*_resolvable` flags in every metrics file; bootstrap 95% CIs |
| Dedup only *within* splits → train/test overlap inflates scores | Normalised cross-split dedup, conflicting-label removal, train decontaminated against NotInject/external sets, SHA-256 of frozen splits |
| Semantic prototype features computed with centroids that **include the row itself** | Out-of-fold prototypes on training data |
| Embeddings recomputed for fit/transform and for every regime | On-disk embedding cache; `fit_transform` encodes once |
| Single 0.5 threshold; headline metrics saturated | Thresholds chosen on **validation only**; NotInject FPR at 3 operating points (0.5, val-F1, val-1%FPR); external OOD sets |
| Structural family largely duplicated the lexicon | New **use-vs-mention** group (quoted? discussed? question? second-person command?) + per-group ablation |
| LightGBM on 28k sparse columns (slow, dominated by TF-IDF) | `stacked` model: sparse TF-IDF → out-of-fold logistic score → boosted trees on [score + dense features]. Same architecture for every regime. Falls back to sklearn HistGradientBoosting if LightGBM is absent |
| Training data teaches "trigger word = attack" | Hard-negative weighting of benign rows containing trigger phrases (`training.hard_negative_weight`) |
| One seed, no significance | Multi-seed runs; paired bootstrap between regimes |

### Regimes
Required (proposal): `surface_only`, `surface_semantic`, `full_hybrid`.
Supplementary (complete the 2³ factorial, cheap thanks to caching): `surface_structural`,
`structural_only`, `semantic_only`, `semantic_structural`.
Within-family ablation: `features.structural.groups` (role, delimiter, position, nesting, syntax, usemention).

### Metrics
Headline: **NotInject FPR @ val-1%-FPR threshold** (with Wilson CI, per trigger count),
**TPR@1% / 0.1% FPR** (bootstrap CI), **cross-dataset ROC-AUC**.
Also: F1, precision, recall, accuracy, ROC-AUC, AP, latency. NotInject accuracy = 1 − FPR.

## Reproduce

```bash
# 1. environment
python -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 2. offline plumbing check (no network, ~1 min) -- numbers are synthetic, NOT results
python scripts/make_offline_fixture.py --config configs/offline_fixture.yaml
python scripts/run_ablation.py --config configs/offline_fixture.yaml --all-regimes
pytest -q

# 3. REAL smoke test (4k train / 4k test subsample, minutes on CPU)
python scripts/download_data.py --config configs/smoke.yaml
python scripts/run_ablation.py  --config configs/smoke.yaml

# 4. full run (40k train, full test, 3 seeds; embeddings are cached after the first regime)
python scripts/download_data.py
python scripts/run_ablation.py              # 3 required regimes
python scripts/run_ablation.py --all-regimes
python scripts/generate_report_figures.py
```

Outputs land in `artifacts/results/`: `ablation_summary.md` (paste into the report),
`ablation_summary.json`, `ablation_runs.json`, `paired_comparisons.json`, per-run `metrics.json`
(including NotInject false-positive examples for error analysis) and figures in `artifacts/figures/`.

## Known limitations (state them in the report)
* English, single-turn, static attacker; NotInject is LLM-generated and includes multilingual prompts that TF-IDF handles poorly.
* jayavibhav/prompt-injection is a merged dataset of mixed provenance; in-distribution scores are not evidence of deployment performance.
* Data splits are frozen once at download time; seeds vary model/CV randomness only.
* The offline fixture is synthetic. Never report its numbers.

## References (verified to exist; re-read before citing numbers)
* Li, Liu, Zhang, Xiao. *PIGuard: Prompt Injection Guardrail via Mitigating Overdefense for Free.* ACL 2025. (NotInject; arXiv 2410.22770)
* Jacob, Alzahrani, Hu, Alomair, Wagner. *PromptShield: Deployable Detection for Prompt Injection Attacks.* 2025. (arXiv 2501.15145)
* *PIDS-Bench: Evaluating Prompt-Injection Detectors Under Over-Defense, Obfuscation, and Distribution Shift.* (arXiv 2609.15017)
* *Prompt Injection Detection is Regime-Dependent: A Deployment-Aware Evaluation with Interpretable Structural Signals.* (arXiv 2605.26999) — closest prior work to this project.
* *When Benchmarks Lie: Evaluating Malicious Prompt Classifiers Under True Distribution Shift.* (arXiv 2602.14161)
* Perez & Ribeiro (2022); Liu et al. (2023) from the proposal. **The "Dzhaliuk et al. (2026)" entry in the earlier README could not be located; verify it before citing.**
