# Report tables (auto-generated)

## Main ablation

| Regime | F1 | AUC | TPR@1%FPR | TPR@0.1%FPR | NotInject FPR @val-1% | NotInject FPR @0.5 | #feat | deepset AUC |
|---|---|---|---|---|---|---|---|---|
| surface_only | 0.981 | 0.998 | 0.969 | 0.867 | 0.457 | 0.552 | 28033 | 0.787 |
| surface_semantic | 0.982 | 0.998 | 0.974 | 0.893 | 0.289 | 0.442 | 28420 | 0.717 |
| full_hybrid | 0.983 | 0.998 | 0.974 | 0.894 | 0.342 | 0.463 | 28454 | 0.723 |


## Compute cost

| Regime | #feat | Train: features (s) | Train: fit (s) | Latency mean (ms) | p95 (ms) | surface ms | semantic ms | structural ms | classifier ms | Model (MB) |
|---|---|---|---|---|---|---|---|---|---|---|
| surface_only | 28033 | 89.3 | 21.1 | 8.78 | 10.98 | 5.96 | 0.00 | 0.00 | 2.63 | 2.40 |
| surface_semantic | 28420 | 884.6 | 32.6 | 38.81 | 51.87 | 6.47 | 28.40 | 0.00 | 3.08 | 2.45 |
| full_hybrid | 28454 | 136.5 | 32.6 | 40.36 | 53.13 | 6.39 | 28.40 | 1.41 | 3.06 | 2.46 |
_Latency is single-example (batch size 1) on this CPU with the embedding cache bypassed. Training feature time excludes embeddings already cached by an earlier regime._


## Structural group ablation

| Removed group | Δ TPR@1%FPR | Δ NotInject FPR @val-1% | Δ NotInject FPR @0.5 | Δ deepset AUC |
|---|---|---|---|---|
| (none: all groups) | +0.000 | +0.000 | +0.000 | +0.000 |
| role | -0.000 | +0.003 | -0.004 | +0.012 |
| delimiter | -0.000 | +0.003 | -0.004 | +0.012 |
| position | -0.000 | -0.019 | +0.009 | +0.007 |
| nesting | +0.000 | -0.010 | +0.006 | +0.012 |
| syntax | -0.000 | -0.038 | -0.021 | -0.002 |
| usemention | +0.000 | -0.010 | -0.001 | -0.004 |

_Δ = variant minus all-groups reference. For FPR columns, lower is better._


## Paired bootstrap comparisons

| Comparison (A minus B) | Metric | Δ mean | 95% CI | p |
|---|---|---|---|---|
| surface_semantic_minus_surface_only | AUC | +0.0003 | [+0.0002, +0.0004] | 0.000 |
| surface_semantic_minus_surface_only | TPR@1%FPR | +0.0047 | [+0.0027, +0.0069] | 0.000 |
| surface_semantic_minus_surface_only | NotInject FPR @val-1% | -0.1677 | [-0.2183, -0.1180] | 0.000 |
| full_hybrid_minus_surface_semantic | AUC | +0.0000 | [-0.0000, +0.0001] | 0.536 |
| full_hybrid_minus_surface_semantic | TPR@1%FPR | +0.0001 | [-0.0016, +0.0014] | 0.920 |
| full_hybrid_minus_surface_semantic | NotInject FPR @val-1% | +0.0529 | [+0.0265, +0.0826] | 0.000 |
| full_hybrid_minus_surface_only | AUC | +0.0003 | [+0.0002, +0.0004] | 0.000 |
| full_hybrid_minus_surface_only | TPR@1%FPR | +0.0048 | [+0.0026, +0.0071] | 0.000 |
| full_hybrid_minus_surface_only | NotInject FPR @val-1% | -0.1149 | [-0.1593, -0.0708] | 0.000 |

## Figures

- `fig01_headline_metrics.png`
- `fig02_notinject_overdefense.png`
- `fig03_notinject_by_triggers.png`
- `fig04_lowfpr_roc.png`
- `fig05_pr_curves.png`
- `fig06_score_distributions.png`
- `fig07_confusion_matrices.png`
- `fig08_external_auc.png`
- `fig09_metric_heatmap.png`
- `fig10_paired_deltas.png`
- `fig12_training_time.png`
- `fig13_latency_breakdown.png`
- `fig14_cost_vs_quality.png`
- `fig15_group_ablation.png`
