# Single-Turn Prompt Injection Detection via Lightweight Hybrid Features

**Comparing Surface, Semantic, and Structural Signals**

Graduate research project (CS-860 / CS-818).  
Controlled feature ablation for single-turn prompt-injection detection. **CPU-only**.

---

## Research Questions

1. Do structural/positional features improve binary prompt-injection detection beyond surface (lexical) and semantic (embedding) features alone?
2. Which feature family contributes most to reducing over-defense (false positives on benign text containing trigger words)?
3. How do the different feature families perform across attack categories?

**Primary hypothesis:** A hybrid model (Surface + Semantic + Structural) achieves higher F1 and higher TPR at low FPR (0.1 % / 1 %) than Surface-only or Surface+Semantic baselines.

**Secondary hypothesis:** Structural features yield the largest relative reduction in false positives on the NotInject over-defense benchmark.

---

## Project Structure

```
project/
├── README.md
├── requirements.txt
├── environment.yml
├── .env.example
├── configs/default.yaml
├── src/
│   ├── data/           # download + preprocess
│   ├── features/       # surface, semantic, structural, combiner
│   ├── models/         # logistic / LightGBM factories
│   ├── evaluation/     # metrics + error analysis
│   ├── utils/          # config, seed, logging
│   └── pipeline.py     # train / eval for one regime
├── scripts/
│   ├── download_data.py
│   ├── train.py
│   ├── eval.py
│   ├── run_ablation.py
│   └── generate_report_figures.py
├── tests/
├── artifacts/          # models, logs, results, figures
├── data/               # raw + processed (gitignored in real use)
└── reports/
```

---

## Datasets (public only)

| Dataset | Role | Source |
|---------|------|--------|
| `jayavibhav/prompt-injection` | Primary train / val / test (~327k binary) | Hugging Face |
| NotInject (PIGuard, ACL 2025) | Over-defense evaluation (benign + trigger words) | Paper release / local JSONL |

Optional realism check: PromptShield-style data (disabled by default).

---

## Feature Families (ablation)

| Regime | Features |
|--------|----------|
| `surface_only` | Word + char TF-IDF, trigger lexicon indicators, surface stats |
| `surface_semantic` | + sentence embeddings (`all-MiniLM-L6-v2`) + prototype cosine |
| `full_hybrid` | + structural/positional heuristics (role markers, delimiters, imperative position, nesting, syntax counts) |

Models: **LightGBM** (default) or Logistic Regression. Fully CPU.

---

## Metrics

- Precision, Recall, F1, Accuracy  
- ROC-AUC, Average Precision  
- **TPR @ 0.1 % FPR**, **TPR @ 1 % FPR**  
- **NotInject accuracy** (fraction of trigger-containing benign samples correctly kept as benign)  
- Per-example inference latency  

---

## Quick Start (reproduce main results)

### 1. Environment

```bash
# Option A: conda
conda env create -f environment.yml
conda activate prompt-injection-hybrid

# Option B: venv + pip (recommended for pure CPU torch)
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### 2. Download & preprocess data

```bash
cd project   # repository root
python scripts/download_data.py
```

This pulls `jayavibhav/prompt-injection` from Hugging Face and materialises a NotInject file under `data/raw/`.  
**Important:** The first run creates a clearly marked NotInject *placeholder*. Replace `data/raw/notinject.jsonl` with the official PIGuard NotInject release before final numbers.

### 3. Full ablation (train + evaluate all regimes)

```bash
python scripts/run_ablation.py
```

Outputs:
- `artifacts/models/{regime}/` — fitted feature extractor + classifier  
- `artifacts/results/{regime}/metrics.json` — full metric suite + error examples  
- `artifacts/results/ablation_summary.json` — comparison table  

### 4. Figures for the report

```bash
python scripts/generate_report_figures.py
```

### 5. Single-regime commands (optional)

```bash
python scripts/train.py --regime surface_only
python scripts/eval.py  --regime surface_only
```

---

## Configuration

All hyper-parameters live in `configs/default.yaml` (seeds, TF-IDF sizes, LightGBM params, ablation list, metric targets). Change the config and re-run; no code edits required for standard experiments.

---

## Reproducibility checklist

- [x] Fixed random seed (`seed: 42`)  
- [x] Public datasets only + documented sources  
- [x] `environment.yml` + `requirements.txt`  
- [x] Script-driven pipeline (no notebook-only path)  
- [x] Saved models, metrics, scores, and error examples under `artifacts/`  
- [x] CPU-only (no CUDA required)  

---

## Report & Deliverables

- 6–7 page research report (IEEE / ACL style) covering problem, literature gap, methodology, ablation results, error analysis, limitations, ethics, contribution statement.  
- Presentation slides (10 min + Q&A).  
- This repository (code + README + configs + reproduction commands).

---

## Citation / References (core)

See proposal and literature meta-sheet. Key anchors: Perez & Ribeiro (2022), Liu et al. (2023), PIGuard / NotInject (Li et al., ACL 2025), PromptShield (Jacob et al., 2025), Dzhaliuk et al. (2026) comparative ML study on the same primary dataset.
