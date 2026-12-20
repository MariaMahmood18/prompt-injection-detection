| Regime | #feat | Train: features (s) | Train: fit (s) | Latency mean (ms) | p95 (ms) | surface ms | semantic ms | structural ms | classifier ms | Model (MB) |
|---|---|---|---|---|---|---|---|---|---|---|
| surface_only | 28033 | 89.3 | 21.1 | 8.78 | 10.98 | 5.96 | 0.00 | 0.00 | 2.63 | 2.40 |
| surface_semantic | 28420 | 884.6 | 32.6 | 38.81 | 51.87 | 6.47 | 28.40 | 0.00 | 3.08 | 2.45 |
| full_hybrid | 28454 | 136.5 | 32.6 | 40.36 | 53.13 | 6.39 | 28.40 | 1.41 | 3.06 | 2.46 |
_Latency is single-example (batch size 1) on this CPU with the embedding cache bypassed. Training feature time excludes embeddings already cached by an earlier regime._
