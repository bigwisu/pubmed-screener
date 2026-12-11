# PubMed-Screener-420M (`bigwisu/PubMed-Screener-420M`)

> **AI Use:** The authors used IBM Bob for AI-assisted coding, script development and benchmark execution workflows, and generative AI tools to assist with preliminary prose drafting, syntactic editing and table formatting of the accompanying manuscript. The authors reviewed, validated and edited all code and text, and take full responsibility for the content. The study concepts, experimental design, interpretations and conclusions are the authors' own.

This repository contains **PubMed-Screener-420M**.
PubMed-Screener-420M is an open-weights Small Language Model for Stage-1 systematic review screening.
The model evaluates candidate title and abstract text against a short PICO-aligned screening instruction per review.
A single frozen operating threshold ($\theta^* = 0.028$) classifies candidate citations.

[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model%20Weights-blue)](https://huggingface.co/bigwisu/PubMed-Screener-420M)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

---

## 1. Repository Structure

```
pubmed-screener/
├── pubmed_screener/                           # Production Python package (Apache-2.0)
│   ├── __init__.py                            # Package entry point and constants
│   ├── screener.py                            # PubMedScreener high-level inference interface
│   └── presets.py                             # Standard PICO screening instructions and schemas
├── benchmark/                                 # Scientific benchmark replication scripts
│   ├── README.md                              # Benchmark attribution and terms of use
│   ├── threshold_analysis.py                  # Primary statistical evaluation and cluster bootstrap
│   ├── design2_and_supplementary_analysis.py  # Design 2 Boolean deployment evaluation
│   ├── bm25_baseline.py                       # Pre-specified BM25 lexical baseline on Design 2 pools
│   ├── base_laya_baseline.py                  # Un-fine-tuned Laya comparator on Design 2 pools
│   ├── per_review_workload.py                 # Per-review post-Boolean workload (Table B.9)
│   ├── level1_category_audit.py               # Level 1 abstract length error categorization
│   ├── rq3_mechanical_analysis.py             # RQ3 noise-floor score decomposition
│   ├── rq3_instruction_counterfactual/        # Level 2 pre-declared instructions; exploratory v2/v3 scripts and specs
│   └── sr_review_objectives.json              # PICO-aligned screening instructions for all 66 benchmark reviews
├── docs/                                      # Technical specifications (ASD-STE100 / Arc42)
│   ├── design1_cross_topic_matrix.md          # Design 1 cross-topic matrix specification
│   ├── design2_boolean_search_deployment.md   # Design 2 Boolean deployment specification
│   ├── bm25_baseline_protocol.md              # Pre-specified BM25 baseline protocol (frozen before the run)
│   ├── appendix_b_per_review_recall.md        # Appendix B: per-review recall table
│   ├── appendix_c_level1_rule.md              # Appendix C: Level 1 abstract length decision rule
│   └── appendix_d_reporting_checklist.md      # Appendix D: reporting standards checklist
├── outputs/                                   # Canonical benchmark scores
│   ├── soces_pico_laya_e2e_results.parquet   # Benchmark result table (1,024,980 rows)
│   ├── per_review_recall.csv                  # Appendix B per-review recall (62 reviews)
│   ├── base_laya/                             # Un-fine-tuned Laya scores on the 14,796 post-Boolean pairs
│   ├── rq3_counterfactual/                    # Level 2 original-vs-counterfactual scores
│   ├── expanded_specificity/                  # Exploratory v2 per-record scores and summary
│   └── expanded_specificity_v3/               # Exploratory v3 per-record scores and summary
├── publication/                               # Summary tables and audit results
│   └── tables/                                # Tabular results matching manuscript
├── scripts/                                   # Upstream data builders
│   └── build_synergy_dataset.py               # Zero-leakage training data builder
├── laya/                                      # Laya submodule fork (bigwisu/laya)
├── screen_with_model.py                       # Standalone CLI screening engine
├── requirements.txt                           # Pinned Python dependencies
├── CITATION.cff                               # Machine-readable academic citation metadata
├── LICENSE                                    # Apache License 2.0
└── README.md                                  # Repository documentation
```

---

## 2. Quickstart: Local Citation Screening

### 2.1 Installation
Clone the repository and install dependencies in a virtual environment:

```bash
git clone --recurse-submodules https://github.com/bigwisu/pubmed-screener.git
cd pubmed-screener

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2.2 Programmatic Python API
Use `PubMedScreener` directly in Python scripts:

```python
from pubmed_screener import PubMedScreener

# Load the screener (single global threshold theta* = 0.028)
screener = PubMedScreener()

pico_objective = (
    "Does this study provide potentially relevant evidence on direct oral anticoagulants "
    "versus low-molecular-weight heparin for cancer-associated venous thromboembolism?"
)

title = "Apixaban for the Treatment of Venous Thromboembolism in Patients with Cancer."
abstract = (
    "BACKGROUND: Direct oral anticoagulants are an alternative to low-molecular-weight heparin for "
    "the treatment of venous thromboembolism in patients with cancer. METHODS: In a randomized trial, "
    "we evaluated oral apixaban versus subcutaneous dalteparin..."
)

# Screen citation
result = screener.screen(
    review_objective=pico_objective,
    title=title,
    abstract=abstract
)

print(result)
# {'score': 0.0842, 'decision': 'INCLUDE', 'included': True, 'threshold': 0.028}
```

### 2.3 Standalone CLI Screening
Run screening over candidate lists from the command line:

```bash
python screen_with_model.py --model bigwisu/PubMed-Screener-420M --sr 22422870 --threshold 0.028
```

### 2.4 Real-World Example: Screening a CSV Export from PubMed

A researcher exports search results from PubMed as a CSV with columns `pmid`, `title`, and `abstract`, then screens all records against a PICO-aligned screening instruction in one pass:

**`my_papers.csv`** (excerpt):
```
pmid,title,abstract
38901234,"Effect of metformin on HbA1c in type 2 diabetes: a randomised controlled trial","BACKGROUND: Metformin is a first-line agent for type 2 diabetes. METHODS: We randomised 240 adults..."
38812345,"Sodium-glucose cotransporter-2 inhibitors versus metformin for glycaemic control","OBJECTIVE: To compare SGLT-2 inhibitors with metformin as initial therapy in adults with newly diagnosed type 2 diabetes..."
38723456,"Physical activity interventions and cardiovascular outcomes: a systematic review","BACKGROUND: Aerobic exercise reduces cardiovascular risk. METHODS: We searched MEDLINE and Embase..."
```

**`screen_my_papers.py`**:
```python
import csv
from pubmed_screener import PubMedScreener

# 1. Define your PICO-aligned screening instruction
pico_objective = (
    "Does this study provide potentially relevant evidence on metformin versus "
    "SGLT-2 inhibitors for glycaemic control in adults with type 2 diabetes?"
)

# 2. Load papers from CSV
with open("my_papers.csv", newline="", encoding="utf-8") as f:
    records = list(csv.DictReader(f))
# records = [{"pmid": "...", "title": "...", "abstract": "..."}, ...]

# 3. Load screener (downloads weights from HF on first run, ~843 MB cached locally)
screener = PubMedScreener()

# 4. Screen all records
results = screener.screen_batch(pico_objective, records)

# 5. Print and save candidates
included = [r for r in results if r["included"]]
print(f"{len(included)} / {len(results)} papers flagged for full-text review\n")

with open("candidates.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["pmid", "score", "decision", "threshold"])
    writer.writeheader()
    writer.writerows(included)
```

Run it:
```bash
python screen_my_papers.py
# 2 / 3 papers flagged for full-text review
```

**`candidates.csv`** output:
```
pmid,score,decision,threshold
38901234,0.7431,INCLUDE,0.028
38812345,0.6892,INCLUDE,0.028
```

The model runs entirely on-device (Apple MPS on Apple Silicon, CPU fallback otherwise). No data leaves the machine.

---

## 3. Scientific Reproducibility Matrix

The table below maps manuscript findings to replication scripts and outputs:

| Manuscript Item | Description | Replication Command | Output Location |
|---|---|---|---|
| **Table 2 / RQ1** | Operating point and bootstrap CIs | `python benchmark/threshold_analysis.py` | CLI standard output |
| **Table 3 / RQ2** | Dual-design comparison (Design 1 vs 2) | `python benchmark/design2_and_supplementary_analysis.py` | `publication/tables/phase1_summary.json` |
| **Table 4–5 / RQ3** | Level 1 abstract length error audit | `python benchmark/level1_category_audit.py` | `publication/tables/rq3_level1_summary.json` |
| **RQ3 Mechanics** | Noise-floor score decomposition | `python benchmark/rq3_mechanical_analysis.py` | `publication/tables/rq3_miss_table.csv` |
| **Appendix B** | Per-review recall (62 unseen reviews) | `python benchmark/design2_and_supplementary_analysis.py` | `publication/tables/per_review_recall.csv` |
| **BM25 baseline** | Lexical baseline on the Design 2 pools (protocol: `docs/bm25_baseline_protocol.md`) | `python benchmark/bm25_baseline.py` | `publication/tables/bm25_baseline_summary.json`, `publication/tables/bm25_baseline_per_review.csv` |
| **Base Laya comparator** | Un-fine-tuned `convaiinnovations/laya` scored on the same post-Boolean pools, no threshold applied (scores were produced with `screen_with_model.py --prefiltered` on the published checkpoint) | `python benchmark/base_laya_baseline.py` | `publication/tables/base_laya_summary.json`, `publication/tables/base_laya_per_review.csv` |
| **Appendix B Table B.9 / Supplementary Table S1** | Per-review post-Boolean workload next to recall | `python benchmark/per_review_workload.py` | `publication/tables/per_review_workload.csv`, `publication/tables/per_review_workload_summary.json` |
| **Exploratory v2 / v3** | Widened-instruction counterfactuals (v3: 3 reviews) | `python benchmark/rq3_instruction_counterfactual/expanded_specificity_analysis.py` then `python benchmark/rq3_instruction_counterfactual/v3_specificity_analysis.py` | `outputs/expanded_specificity/`, `outputs/expanded_specificity_v3/` |
| **RQ3 Level 2** | Pre-declared instruction counterfactual (5 reviews) | `python screen_with_model.py --model bigwisu/PubMed-Screener-420M --objectives benchmark/rq3_instruction_counterfactual/alt_objectives.json --base-objectives benchmark/sr_review_objectives.json --output-dir outputs/rq3_counterfactual` | `outputs/rq3_counterfactual/` |

---

## 4. Model Training and Fine-Tuning

Users CAN reproduce model training from base weights.
Training uses the bundled `laya` submodule fork with positive-class weighting (`--pos-weight 8.0`).

### 4.1 Build Training Data from SYNERGY
Construct training pairs from the open SYNERGY dataset:

```bash
pip install synergy-dataset
python scripts/build_synergy_dataset.py --out data/train_pico_synergy.jsonl
```

### 4.2 Fine-Tune Model Weights
Execute fine-tuning with positive-class loss weighting:

```bash
python -m laya.train_cli \
    --data data/train_pico_synergy.jsonl \
    --model-dir convaiinnovations/laya \
    --output-dir models/pubmed_screener_420m \
    --epochs 3 \
    --batch-size 16 \
    --grad-accum 4 \
    --lr 2e-5 \
    --head-lr 1e-4 \
    --pos-weight 8.0 \
    --loss soft-ce
```

---

## 5. Benchmark Results and Data Schemas

### 5.1 Canonical Result File
The file [`outputs/soces_pico_laya_e2e_results.parquet`](outputs/soces_pico_laya_e2e_results.parquet) contains all benchmark scores.
The table stores 1,024,980 rows across 66 systematic reviews.
Table columns:
- `sr_pmid`: Systematic review PubMed identifier.
- `pmid`: Candidate citation PubMed identifier.
- `relevance_score`: Continuous model decision score.
- `confidence`: Model prediction confidence.
- `predicted_include`: Binary decision at threshold $\theta^* = 0.028$.
- `is_inclusion`: Reference systematic review inclusion label.

### 5.2 Legacy Identifier Notice
The file prefix `soces_pico_laya_e2e` is a legacy internal run identifier.
Development logs used this identifier for PubMed-Screener-420M.
All data rows match the published model weights.

### 5.3 Calibration and Test Splits
Four reviews define the calibration set: `22226047`, `22323502`, `22422870`, and `22777524`.
The remaining 62 systematic reviews form the primary test set.

```python
import pandas as pd
df = pd.read_parquet("outputs/soces_pico_laya_e2e_results.parquet")
```

---

## 6. Technical Specifications

Detailed Arc42 specifications:
- [`docs/design1_cross_topic_matrix.md`](docs/design1_cross_topic_matrix.md): Design 1 cross-topic matrix evaluation.
- [`docs/design2_boolean_search_deployment.md`](docs/design2_boolean_search_deployment.md): Design 2 Boolean search deployment evaluation.

---

## 7. Attribution and Citation

PubMed-Screener-420M builds upon open-source software:
- **Laya (`convaiinnovations/laya`):** Propositional decision engine from ConvAI Innovations.
- **ModernBERT (`answerdotai/ModernBERT-large`):** Transformer encoder from Answer.ai and LightOn.

If you use this software or model, please cite the manuscript (submitted to *Array*; not yet peer reviewed). GitHub's "Cite this repository" button reads [`CITATION.cff`](CITATION.cff).

```bibtex
@unpublished{suntoyo2026pubmedscreener,
  title  = {Locally Sovereign Citation Screening: A Small Language Model for Systematic Review Triage},
  author = {Suntoyo, Wisudanto and Sunitiyoso, Yos and Siallagan, Manahan and Hermawan, Pri and Pusponegoro, Hardiono D.},
  year   = {2026},
  note   = {Manuscript submitted to Array. Code: https://github.com/bigwisu/pubmed-screener. Model weights: https://huggingface.co/bigwisu/PubMed-Screener-420M}
}
```

Update this entry with the journal reference if the paper is accepted.
