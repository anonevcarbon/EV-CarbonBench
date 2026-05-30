# Stage 2 — Real-World Multimodal Carbon Accounting Benchmark

This directory contains the **Stage-2** benchmark pipeline of EV-CarbonBench: evaluation of LLMs and VLMs on real-world electric-bus telemetry, multimodal geographic context, physics-based reasoning, and structured report generation.

> ⬅️ For the project overview and Stage 1, see the [root README](../README.md).
> 📊 Data is **not** stored in this directory — download it from Kaggle:
> https://www.kaggle.com/datasets/anonevbench26/ev-carbonbench (folder `stage2/`)

## Highlights

- **10 BYD E6 electric buses, 1,044 trips, 10 days** (Shenzhen, Sep 2024). All VINs anonymized to `BUS_001`–`BUS_010`.
- **1.8 M telemetry rows** at ~1 Hz across **92 columns** (battery / motor / GPS / weather / road).
- **4,176 geographic images** (4 modalities × 1,044 trips): satellite, land-use, road-network, terrain.
- **Dynamically generated benchmark questions** across 7 modules — see §4.

## Directory Layout (Code Only)

```text
stage2/
├── README.md
├── config.py
├── utils.py
├── run_benchmark_v31.py          # main entry — runs evaluation on a given model
├── aggregate_scores.py           # aggregate per-module scores → final geometric mean
├── s1_scoring.py                 # S1-a tolerance-bin scoring
├── g2_cot_questions.py           # G2 CoT question generation
├── s1_energy_questions.py        # S1-a numerical estimation question generation
└── ...                           # see source for the full module list
```

## Expected Data Layout

After downloading the Kaggle dataset, your data root should look like:

```
<DATA_ROOT>/stage2/
├── trip_rows/
│   └── BUS_001/  ...  BUS_010/
│       ├── BUS_00X_trip_NNNN.csv            # per-trip 1Hz telemetry × 92 cols
│       ├── BUS_00X_road_info.csv
│       └── BUS_00X_weather_info.csv
├── images/
│   ├── satellite/BUS_00X/BUS_00X_trip_NNNN.png
│   ├── landuse/BUS_00X/...
│   ├── roadnet/BUS_00X/...
│   └── terrain/BUS_00X/...
├── splits/
│   ├── train_trip_ids.txt   # 70 %
│   ├── dev_trip_ids.txt     # 10 %
│   └── test_trip_ids.txt    # 20 %
└── samples/                  # 5 trips with full data + images for quick inspection
```

## Quick Start

### 1. Configure data root

Edit `config.py` and point `DATA_ROOT` at your downloaded data:

```python
DATA_ROOT = "../data/stage2"  # or an absolute path
```

### 2. Run the full benchmark

```bash
python run_benchmark_v31.py --model <model_name> --modules all
```

Available `--modules` selectors:

- `all` — run every module
- `G1`, `G2`, `G3` — general capabilities
- `S1a`, `S1b`, `S2`, `S3` — domain capabilities

### 3. Aggregate scores

```bash
python aggregate_scores.py \
    --model_name <model_name> \
    --scores_dir output/<model_name>
```

The aggregation uses a **weighted geometric mean**:

```
Score = (G1 · G2 · G3)^(0.4/3) · (S1 · S2 · S3)^(0.6/3)
```

## Evaluation Modules

| Module | Type | # Questions | Scoring |
|---|---|---|---|
| **G1** Visual Recognition | General | ~60 | exact-match / rubric |
| **G2** CoT Reasoning | General | ~60 | LLM-as-Judge |
| **G3** Instruction Following | General | ~40 | rule-check |
| **S1-a** Energy Numerical Estimation | Domain | ~150 | tolerance-bin |
| **S1-b** Physical-Consistency Judgment | Domain | ~35 | exact-match |
| **S2** Carbon-Accounting Report | Domain | 10 reports | LLM-as-Judge |
| **S3** Multimodal Fusion Gain | Domain | ~150 | tolerance-bin |

Questions for G1, G2, G3, S1-a, S1-b, S3 are **dynamically generated** from the trip data and physical models at run time, then expert-reviewed (see paper §3.3 — dynamic generation prevents test-data contamination in future LLMs).

## Notes

- All paths in `config.py` are relative or use placeholder absolute paths; **update them locally** before running.
- API keys must be set via environment variables (`OPENAI_API_KEY`, `DASHSCOPE_API_KEY`, etc.). The released code contains no hardcoded keys.
- Reference outputs (one report per day, ten reports total) are bundled with the Kaggle dataset, not in this directory.
