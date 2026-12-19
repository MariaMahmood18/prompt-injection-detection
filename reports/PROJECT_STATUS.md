# Project Status (living document)

_Last updated: 2026-12-19_

## TL;DR
Pipeline rebuilt around the question the data can actually answer. In-distribution accuracy on
jayavibhav/prompt-injection is saturated (published TF-IDF+LR baselines already reach F1 ≈ 0.97 on a comparable
benchmark), so the contribution is **over-defense at a fixed operating point, low-FPR detection with CIs, and
cross-dataset generalisation**, with a clean 2³ feature ablation. **No real-data results exist yet** — the
sandbox used for this rework could not reach Hugging Face. First action: run the real smoke test below.

## Verified (offline, 19 pytest tests passing)
- Structural features incl. use-vs-mention (and a quote-detection bug caught and fixed by the tests)
- Cross-split dedup, conflicting-label removal, decontamination vs NotInject/external sets
- Out-of-fold semantic prototypes; stacked model; hard-negative weighting
- TPR@FPR equals sklearn's ROC definition; bootstrap CIs; paired bootstrap; Wilson CIs
- End-to-end run of all 7 regimes × 2 seeds + paired comparisons + figures on a synthetic fixture (~40 s)

## NOT verified yet (needs your machine)
- Real downloads: `jayavibhav/prompt-injection` column names, `leolee99/NotInject` (splits `NotInject_one/two/three`, column `prompt` — taken from the dataset card), `deepset/prompt-injections` (`text`,`label`, assumed)
- `sentence-transformers` / `fastembed` backends and LightGBM path (offline tests use the `hashing` backend and sklearn HistGradientBoosting)
- Wall-clock on your CPU (first run embeds ~100k texts once; cached afterwards). Unmeasured; budget 10–30 min.
- Any scientific claim. The fixture is authored by us; its numbers mean nothing.

## Key risk found during the rework (affects how to read results)
Probe on the fixture: with a flat boosted model (no stacking), full_hybrid still over-defends almost as much as
surface-only, while structural_only does not. Cause: lexical features fit the training data perfectly, so the model has
no incentive to use structure → **trigger-word shortcut learning** (the failure PIGuard describes). Consequences:
1. Expect H2 to hold only if training contains diverse trigger-containing benign text. Hard-negative weighting helps only as far as such rows exist.
2. Templated hard-negative augmentation can overfit to its own templates (PIDS-Bench: curated FPR 0.48→0.001, externally sourced 0.31→0.31). NotInject has different provenance, which is why it is the right test.
3. If `full_hybrid` ≈ `surface_only` on NotInject, that is a legitimate (null) answer to RQ2 — report it with CIs, and use `structural_only` / `semantic_structural` + the group ablation to explain why.

## Next actions
| # | Action | Command | Done when |
|---|---|---|---|
| 1 | Real smoke test | `python scripts/download_data.py --config configs/smoke.yaml && python scripts/run_ablation.py --config configs/smoke.yaml` | runs end-to-end; NotInject n = 339; `notinject_is_placeholder: false` |
| 2 | Read `split_stats.json` leakage report | — | know how many test rows overlapped train |
| 3 | Full run | `python scripts/run_ablation.py --all-regimes` | `ablation_summary.md` + `paired_comparisons.json` |
| 4 | Sweep `training.hard_negative_weight` ∈ {1, 3, 10} on **validation** only | edit config | choose by val, then freeze |
| 5 | Structural group ablation | `features.structural.groups` | which group carries H3 |
| 6 | Error analysis | `notinject_false_positives` in `metrics.json` | 10–15 categorised examples (multilingual, quoted, technique questions…) |
| 7 | Report + slides | — | CS-818 structure; limitations below |

## Decision rules (set BEFORE seeing results)
- Hybrid claim supported only if paired-bootstrap 95% CI of the delta excludes 0 on TPR@1%FPR **or** NotInject FPR, consistently over seeds.
- If NotInject FPR @val-1% is > 0.4 for every regime: say so; add one diversity lever (weight sweep or a documented public benign hard-negative source), do not tune on NotInject.
- Never tune thresholds, weights or features on NotInject or external sets.

## Open items
- Literature: "Dzhaliuk et al. (2026)" from the original README could not be found — verify or drop. PIDS-Bench / regime-dependence numbers were read through a web summary: re-read the papers before quoting.
- Optional extension if time allows: leave-one-dataset-out across sources (cf. arXiv 2602.14161); PromptShield-style data for a realism check.
