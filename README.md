# Single-Turn Prompt Injection Detection via Lightweight Hybrid Features

**Comparing Surface, Semantic, and Structural Signals** · CPU-only · public data only

## 1. Project description

Single-turn prompt-injection detectors score very high on in-distribution benchmarks, then
fail where it matters: they flag benign text that merely *contains* attack vocabulary
("over-defense"), and they must hold up at the very low false-positive rates a deployed filter
needs. This project asks whether cheap, inspectable **structural** signals (role markers,
delimiters, position, nesting, syntax, and use-vs-mention cues) add value beyond **surface**
(lexical) and **semantic** (sentence-embedding) signals.

All three families feed the same model architecture, so differences between regimes come from
the features, not the classifier. Everything runs on a CPU.

**Main findings (full data, seed 42; details in Section 5):**
* In-distribution detection is saturated (F1 0.981 to 0.983, AUC 0.998 for all three regimes).
* Semantic features give a small but statistically clear gain at 1% FPR and cut NotInject
  over-defense from 45.7% to 28.9% (paired 95% CI on the difference: [-0.22, -0.12]).
* Structural features did **not** help in this setup. They add nothing to detection
  (ΔAUC +0.0000, p = 0.54). In the seed-42 main run NotInject over-defense is higher than for
  surface+semantic (0.342 vs 0.289), but the full hybrid varies across seeds
  (0.342 / 0.265 / 0.304, mean 0.304 ± 0.031), so this gap is within seed variance until all
  regimes are run with three seeds.
* All regimes over-defend heavily on NotInject, consistent with published reports of
  trigger-word shortcut learning.

## 2. Research questions and hypotheses

1. Do structural/positional features improve detection beyond surface and semantic features?
2. Which feature family contributes most to reducing over-defense?
3. How do the families perform across datasets?

| Hypothesis | Statement | Outcome |
|---|---|---|
| H1 | Full hybrid > surface+semantic > surface-only on TPR@1%/0.1% FPR and cross-dataset AUC | **Partly supported.** Semantic > surface on TPR@1%FPR (+0.005) and TPR@0.1%FPR (0.867 to 0.893). Full hybrid is not better than surface+semantic. Cross-dataset AUC is not improved (deepset: 0.787 / 0.717 / 0.723). |
| H2 | Structural features reduce NotInject FPR at the validation-1%-FPR operating point | **Not supported.** No reduction: seed-42 FPR is 0.342 vs 0.289 for surface+semantic, and the full hybrid's three-seed mean is 0.304 ± 0.031. |
| H3 | Gains come from the use-vs-mention group | **Cannot be tested:** there is no structural gain to attribute. Single-group removal changes are within noise. |

Null and negative results are reported as such.

## 3. Datasets (all public)

| Role | Dataset | Notes |
|---|---|---|
| Train / validation / test | [`jayavibhav/prompt-injection`](https://huggingface.co/datasets/jayavibhav/prompt-injection) | Training subsample of 40,000 rows (`max_train_samples`), 10% of it held out for validation. Full test split kept (33,093 benign test rows, enough to resolve 0.1% FPR). |
| Over-defense test (evaluation only) | [`leolee99/NotInject`](https://huggingface.co/datasets/leolee99/NotInject) | 339 benign prompts, 113 each with 1, 2 or 3 trigger words (Li et al., ACL 2025). Never used for training or tuning. |
| External OOD test (evaluation only) | [`deepset/prompt-injections`](https://huggingface.co/datasets/deepset/prompt-injections) | 116 rows. Small and noisy. Never trained on. |

The data is not stored in this repository. `python scripts/download_data.py` downloads it from
Hugging Face into `data/` and writes a leakage report and SHA-256 checksums of the frozen splits.

Leakage controls: normalized cross-split de-duplication, conflicting-label removal, and removal
of training rows that overlap NotInject or the external set.

## 4. Method

**Feature families**
* **Surface:** word TF-IDF (20k) + character TF-IDF (8k) + trigger-phrase lexicon + text statistics.
* **Semantic:** `all-MiniLM-L6-v2` embeddings + out-of-fold prototype cosine similarities.
* **Structural:** deterministic heuristics in six groups: `role`, `delimiter`, `position`,
  `nesting`, `syntax`, `usemention`.

**Model (identical for every regime).** `StackedClassifier`: sparse TF-IDF block, then logistic
regression (out-of-fold logit), then gradient-boosted trees (LightGBM if installed, else
scikit-learn HistGradientBoosting) on the logit plus dense features. Class-balanced weights and
hard-negative weighting (benign rows containing trigger phrases, weight 3.0).

**Regimes.** Required: `surface_only`, `surface_semantic`, `full_hybrid`. Supplementary
(`--all-regimes`): `surface_structural`, `structural_only`, `semantic_only`, `semantic_structural`.

**Evaluation protocol**
* Thresholds are chosen on validation data only (`default_0.5`, `val_max_f1`, `val_fpr1pct`).
  NotInject and the external set are never used for tuning.
* Metrics: F1, ROC-AUC, TPR@1%FPR, TPR@0.1%FPR, NotInject accuracy (= 1 - FPR), external AUC,
  plus latency, training time and model size.
* Stratified bootstrap 95% CIs, paired bootstrap between regimes, Wilson CIs for NotInject.
* Every metrics file carries `n_negatives` and `*_resolvable` flags, so an unresolvable
  low-FPR estimate is never presented as meaningful.

## 5. Results (full data; main table: seed 42)

Source: `artifacts/results/report_tables.md` (auto-generated; this table is copied from it).

| Regime | F1 | AUC | TPR@1%FPR | TPR@0.1%FPR | NotInject FPR @val-1% | NotInject FPR @0.5 | deepset AUC |
|---|---|---|---|---|---|---|---|
| surface_only | 0.981 | 0.998 | 0.969 | 0.867 | 0.457 | 0.552 | 0.787 |
| surface_semantic | 0.982 | 0.998 | 0.974 | 0.893 | 0.289 | 0.442 | 0.717 |
| full_hybrid | 0.983 | 0.998 | 0.974 | 0.894 | 0.342 | 0.463 | 0.723 |

Compute cost (CPU, batch size 1, embedding cache bypassed):

| Regime | Latency mean (ms) | p95 (ms) | Model size (MB) |
|---|---|---|---|
| surface_only | 8.8 | 11.0 | 2.40 |
| surface_semantic | 38.8 | 51.9 | 2.45 |
| full_hybrid | 40.4 | 53.1 | 2.46 |

The MiniLM encoder accounts for about 28 ms of the hybrid latency. The structural features add
about 1.4 ms. Model sizes exclude the encoder weights.

Paired bootstrap differences (selected): surface_semantic minus surface_only, TPR@1%FPR
+0.0047 (CI [+0.0027, +0.0069]); full_hybrid minus surface_semantic, AUC +0.0000 (p = 0.54),
NotInject FPR @val-1% +0.0529 (CI [+0.0265, +0.0826]). All pairs are in `paired_comparisons.json`.

Structural group ablation (`group_ablation.md`, mean over seeds 42, 43, 44): removing any
single group leaves detection unchanged (TPR@1%FPR 0.973 in every variant). NotInject FPR
at the val-1% threshold for the full hybrid is 0.304 ± 0.031 (std over seeds); the variants
differ from it by at most 0.04, which is about one seed standard deviation, so the group
differences should not be read as a ranking.

Figures (`artifacts/figures/`): 14 PNGs covering headline metrics, over-defense at three
operating points, ROC/PR, score distributions, confusion matrices, external AUC, a metric
heatmap, paired differences, training time, latency breakdown, cost-versus-quality and the
group ablation. Figure 11 (seed variance) is produced only when more than one seed is run.

## 6. Limitations (please read)

* **Seeds.** The main three-regime table uses seed 42 only. Seed variance is measured only for
  the full hybrid (seeds 42 to 44, from the group ablation) and is large for NotInject FPR
  (std 0.031), comparable to the gaps between regimes. Differences in NotInject FPR between
  regimes need `run_ablation.py --seeds 42 43 44` before being claimed. The paired-bootstrap
  confidence intervals resample test prompts only, not seeds.
* NotInject over-defense is high for every regime (29% to 55% of benign prompts flagged). The
  deployed use of these models without further mitigation is not supported by these results.
* The deepset external set has 116 rows and no confidence interval. The ordering of regimes on
  it is unstable (it reversed between the smoke run and the full run). Its language mix was not verified.
* The structural heuristics are hand-written and English-only. A null result here does not show
  that structural cues cannot help under another design, for example an attack-type-held-out
  split or a model that cannot rely on trigger words.
* The primary dataset is merged from mixed sources, so in-distribution scores are not evidence
  of deployment performance. The training set is a 40,000-row subsample.
* Single-turn, English, static attacker only. NotInject is LLM-generated.
* Splits are frozen once at download time. Seeds vary model and cross-validation randomness only.
* The offline fixture (`configs/offline_fixture.yaml`) is synthetic and exists only to test
  the code. Never report its numbers.

## 7. Setup

Requires Python 3.10 or newer.

```bash
# Option A: conda (the setup used for the reported results; environment name: aiproj)
conda create -n aiproj python=3.10
conda activate aiproj
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# Option A2: conda from the environment file (environment.yml, name: prompt-injection-hybrid;
# provided for convenience, not the setup used for the reported results)
# conda env create -f environment.yml && conda activate prompt-injection-hybrid

# Option B: venv
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# Check the install (19 tests, no network needed)
pytest -q
```

LightGBM is optional. Without it the code falls back to scikit-learn HistGradientBoosting.

## 8. Reproduce the main results

All commands run from the repository root. Seeds are fixed in `configs/default.yaml`
(`seeds: [42, 43, 44]`). The main three-regime table was produced with `--seeds 42`; the
structural group ablation reads its seeds from the config, so it ran seeds 42, 43 and 44.

```bash
# 1. Download data, de-duplicate, write leakage report and checksums
python scripts/download_data.py

# 2. Train and evaluate the three required regimes (main results, seed 42)
python scripts/run_ablation.py --seeds 42

# 3. Structural group ablation (seeds 42, 43, 44 from the config)
python scripts/run_group_ablation.py

# 4. Figures and report tables
python scripts/generate_report_figures.py
```

Measured training cost on a Ryzen 7 5800H (8 cores, 16 GB RAM, CPU only), feature
extraction plus fitting: `surface_only` 110 s; `surface_semantic` 917 s, which includes
embedding every text once with MiniLM; `full_hybrid` 169 s, because the embeddings are cached on
disk and reused. See `artifacts/results/ablation_runtime.md`.

Other runs supported by the scripts:
```bash
python scripts/run_ablation.py --seeds 42 43 44        # add seed variance to the main table (also fills fig11)
python scripts/run_ablation.py --all-regimes           # add the 4 supplementary regimes
python scripts/download_data.py --config configs/smoke.yaml
python scripts/run_ablation.py  --config configs/smoke.yaml   # quick smoke test (4k subsample)
```

**Outputs** (`artifacts/results/`): `report_tables.md` (all tables), `ablation_summary.md/.json`,
`ablation_runtime.md`, `ablation_runs.json`, `paired_comparisons.json`, `group_ablation.md/.json`,
and a per-run `metrics.json` with NotInject false-positive examples for error analysis.
Figures are written to `artifacts/figures/`.

Large artifacts (`data/`, trained models, embedding cache, logs) are excluded by `.gitignore`.
They are regenerated by the commands above.

## 9. Demo

```bash
python scripts/demo.py --config configs/default.yaml --regime full_hybrid --seed 42
```
Opens a local page (127.0.0.1:8000, white background) that scores a prompt, shows the verdict
at three thresholds, and lists the structural cues found. It needs a trained model, so run
step 2 of Section 8 first. A command-line mode is available: `python scripts/demo.py --text "..."`.

## 10. Repository layout

```
configs/    default.yaml (full run), smoke.yaml (4k subsample), offline_fixture.yaml (synthetic, tests only)
scripts/    download_data.py, run_ablation.py, run_group_ablation.py, generate_report_figures.py,
            train.py, eval.py, demo.py, make_offline_fixture.py
src/        data/ (download, preprocess), features/ (surface, semantic, structural, combiner),
            models/ (classifiers), evaluation/ (metrics, summary, error_analysis), pipeline.py, utils/
tests/      pytest suite (19 tests)
artifacts/  results/ and figures/ (generated)
reports/    PROJECT_STATUS.md
```

## 11. References

All entries were checked to exist (arXiv or proceedings pages). Author lists are abbreviated.

* Li, Liu, et al. *InjecGuard: Benchmarking and Mitigating Over-defense in Prompt Injection Guardrail Models* (released as PIGuard, ACL 2025). Introduces NotInject. arXiv 2410.22770.
* Akinrele et al. *Prompt Injection Detection is Regime-Dependent: A Deployment-Aware Evaluation with Interpretable Structural Signals.* PMLR 348, 2026. arXiv 2605.26999. Closest prior work.
* Jacob et al. *PromptShield: Deployable Detection for Prompt Injection Attacks.* 2025. arXiv 2501.15145.
* *PIDS-Bench: Evaluating Prompt-Injection Detectors Under Over-Defense, Obfuscation, and Distribution Shift.* arXiv 2609.15017.
* Ayub and Majumdar. *Embedding-based classifiers can detect prompt injection attacks.* arXiv 2410.22284.
* DMPI-PMHFE, a dual-channel feature-fusion prompt-injection detector. arXiv 2506.06384.
* *When Benchmarks Lie* (leave-one-dataset-out evaluation of prompt-injection classifiers). arXiv 2602.14161.