# EV-CarbonBench

**A Comprehensive Benchmark and Domain Dataset for Assessing LLMs in Electric Bus Energy and Carbon Analysis**

*Anonymous release for NeurIPS 2026 Datasets and Benchmarks Track.*

---

## 1. Overview

EV-CarbonBench is a two-stage benchmark for evaluating Large Language Models (LLMs) in the electric-bus energy and carbon-accounting domain.

| Stage | Purpose | Data | Code |
|---|---|---|---|
| **Stage 1** | General domain understanding (textbook + QA reasoning) | 30K QA pairs + 209-question benchmark + 3 subject textbooks | [`stage1/`](stage1/) |
| **Stage 2** | Real-world multimodal carbon accounting | 1,044 EV bus trips + 4,176 geographic images, plus dynamically-generated benchmark questions | [`stage2/`](stage2/) |

> **Stage-2 benchmark is dynamically generated** from the Stage-2 raw data via the code in `stage2/`, so no separate benchmark file is shipped. See the paper, Section 3.3, for the rationale (avoiding test-data contamination in future LLMs).

## 2. Datasets

All datasets are hosted on Kaggle under a single repository:

🔗 **https://www.kaggle.com/datasets/anonevbench26/ev-carbonbench**

Kaggle directory layout:

```
ev-carbonbench/
├── stage1/
│   ├── EV-CarbonData_stage1_30K_QA.json     # 30K supervised QA pairs
│   └── EV-CarbonBench-stage1-209.json       # 209-question evaluation benchmark
└── stage2/
    ├── trip_rows/                            # per-trip telemetry CSVs (10 anonymized buses × ~100 trips)
    ├── images/{satellite,landuse,roadnet,terrain}/   # 4,176 geographic images
    ├── splits/                               # train/dev/test trip-id splits
    └── samples/                              # 5-trip preview for quick reviewer inspection
```

The dataset is released under **CC-BY-4.0** and ships with a Croissant 1.0 + RAI metadata file (`croissant.json`).

## 3. Quick Start

### 3.1 Clone this repository

```bash
git clone https://github.com/anonevcarbon/EV-CarbonBench.git
cd EV-CarbonBench
pip install -r requirements.txt
```

### 3.2 Download data from Kaggle

```bash
pip install kaggle
# follow https://www.kaggle.com/docs/api to set up ~/.kaggle/kaggle.json

# Download everything (~1.55 GB)
kaggle datasets download -d anonevbench26/ev-carbonbench -p ./data --unzip
```

After unzipping you will have `./data/stage1/...` and `./data/stage2/...` matching the layout above.

### 3.3 Run Stage-1 evaluation

```bash
cd stage1
python scripts/benchmark_compare.py \
    --benchmark-file ../data/stage1/EV-CarbonBench-stage1-209.json \
    --base-model-path /path/to/base-model \
    --adapter-path /path/to/lora-adapter \
    --output-dir outputs/eval_baseline \
    --prompt-style baseline
```

See [`stage1/README.md`](stage1/README.md) for the full list of prompt modes, RAG variants, and training configs.

### 3.4 Run Stage-2 evaluation

```bash
cd stage2
python run_benchmark_v31.py --model <model_name> --modules all \
    --data-root ../data/stage2
python aggregate_scores.py --model_name <model_name> \
    --scores_dir output/<model_name>
```

See [`stage2/README.md`](stage2/README.md) for module breakdown (G1, G2, G3, S1-a, S1-b, S2, S3) and scoring methodology.

## 4. Repository Layout

```
EV-CarbonBench/
├── README.md                # this file
├── LICENSE                  # MIT (code) — data license is CC-BY-4.0 on Kaggle
├── requirements.txt
├── stage1/                  # general-domain QA + textbook + 209-question bench
│   ├── README.md            # detailed Stage-1 instructions
│   ├── scripts/             # benchmark_compare.py, benchmark_compare_rag.py, ...
│   ├── train/configs/       # qwen25 / glm4 / llama3 / yi15 LoRA configs
│   └── tests/eval/
├── stage2/                  # real-world multimodal pipeline
│   ├── README.md            # Stage-2 instructions
│   ├── run_benchmark_v31.py
│   ├── aggregate_scores.py
│   ├── s1_scoring.py
│   └── ...
└── docs/
    └── DATA.md              # detailed data documentation
```

## 5. Citation

```bibtex
@inproceedings{evcarbonbench2026,
  title  = {{EV-CarbonBench}: A Comprehensive Benchmark and Domain Dataset
            for Assessing LLMs in Electric Bus Energy and Carbon Analysis},
  author = {Anonymous},
  booktitle = {Advances in Neural Information Processing Systems
               (NeurIPS) Datasets and Benchmarks Track},
  year   = {2026}
}
```

## 6. License

- **Code** in this repository: MIT License (see [`LICENSE`](LICENSE)).
- **Data** on the Kaggle repository: CC-BY-4.0 (see the Kaggle dataset page).

## 7. Anonymous Review

This repository is prepared for double-blind peer review. All author names, affiliations, local file paths, API keys, and machine identifiers have been removed. Please open an OpenReview discussion for questions during the review period.
