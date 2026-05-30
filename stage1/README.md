# Stage 1 — General-Domain EV Benchmark

This directory contains the **Stage-1** benchmark, training configurations, and evaluation scripts used in the EV-domain question-answering experiments of EV-CarbonBench.

The release is prepared for anonymous peer review. Personal paths, local machine identifiers, and author metadata have been removed.

> ⬅️ For the project overview and Stage 2, see the [root README](../README.md).
> 📊 Data is **not** stored in this directory — download it from Kaggle:
> https://www.kaggle.com/datasets/anonevbench26/ev-carbonbench (folder `stage1/`)

## Directory Layout (Code Only)

```text
stage1/
├── README.md           # this file
├── scripts/            # evaluation & data-prep scripts
├── tests/eval/         # pytest test cases
└── train/configs/      # LoRA-SFT YAML configs (Qwen / GLM / LLaMA / Yi)
```

## Expected Data Layout

After downloading the Kaggle dataset and unzipping, set up your data root like:

```
<DATA_ROOT>/stage1/
├── EV-CarbonData_stage1_30K_QA.json    # 30K supervised QA pairs
└── EV-CarbonBench-stage1-209.json      # 209-question benchmark
```

If you want to reconstruct the textbook / subject-QA layout (`qa_english/`, `textbooks/`, `subject_qa_*/`) used in the scripts below, see `docs/DATA.md` in the repo root.

## Subject File Mapping

| English file name | Subject |
| --- | --- |
| `thermodynamics_and_energy_systems.json` | Thermodynamics and Energy Systems |
| `electrochemistry_and_battery_modeling.json` | Electrochemistry and Battery Modeling |
| `vehicle_dynamics_and_energy_consumption_modeling.json` | Vehicle Dynamics and Energy Consumption Modeling |

## Benchmark Evaluation

The main benchmark file is:

```text
<DATA_ROOT>/stage1/EV-CarbonBench-stage1-209.json
```

### Vanilla / Zero-CoT / Few-CoT

`benchmark_compare.py` supports multiple prompting modes through `--prompt-style`:

```bash
python scripts/benchmark_compare.py \
  --benchmark-file <DATA_ROOT>/stage1/EV-CarbonBench-stage1-209.json \
  --base-model-path /path/to/base-model \
  --adapter-path /path/to/lora-adapter \
  --output-dir outputs/eval_vanilla \
  --max-new-tokens 128 \
  --prompt-style baseline
```

Available prompt styles:

- `baseline`
- `cot`
- `concise-cot`
- `few-shot-cot`

### QA-based RAG / Textbook-based RAG

```bash
python scripts/benchmark_compare_rag.py \
  --benchmark-file <DATA_ROOT>/stage1/EV-CarbonBench-stage1-209.json \
  --base-model-path /path/to/base-model \
  --adapter-path /path/to/lora-adapter \
  --output-dir outputs/eval_rag_qa \
  --rag-source qa \
  --qa-dir <DATA_ROOT>/stage1/qa_english \
  --top-k 3 \
  --max-new-tokens 128
```

For textbook RAG:

```bash
python scripts/benchmark_compare_rag.py \
  --benchmark-file <DATA_ROOT>/stage1/EV-CarbonBench-stage1-209.json \
  --base-model-path /path/to/base-model \
  --adapter-path /path/to/lora-adapter \
  --output-dir outputs/eval_rag_textbook \
  --rag-source textbook \
  --textbook-path <DATA_ROOT>/stage1/textbooks/ev_textbooks_pretrain_cleaned.json \
  --top-k 3 \
  --max-new-tokens 128
```

## Training

EV-specific training configuration files live under `train/configs/`:

- `train/configs/qwen25_ev_qa_sft.yaml`
- `train/configs/glm4_ev_qa_sft.yaml`
- `train/configs/llama3_ev_qa_sft.yaml`
- `train/configs/yi15_ev_qa_sft.yaml`

These configuration files assume a LlamaFactory installation providing `llamafactory-cli`.

```bash
llamafactory-cli train train/configs/qwen25_ev_qa_sft.yaml
```

## Building English Train / Validation / Test Splits

```bash
python scripts/split_ev_qa_english_dataset.py \
  --input-dir <DATA_ROOT>/stage1/qa_english \
  --output-dir <DATA_ROOT>/stage1/ev_sft_en \
  --val-ratio 0.05 \
  --test-ratio 0.05 \
  --seed 42
```

This produces:

- `ev_en_all_train.json`
- `ev_en_all_val.json`
- `ev_en_all_test.json`

…plus a `dataset_info_patch.json` you can merge into your local `dataset_info.json`.

## Tests

```bash
pytest tests/eval -q
```

## Notes

- This directory is intentionally minimal and only contains the Stage-1 assets needed for anonymous review and reproduction.
- Training configs use placeholder model paths and output paths — update them locally before running experiments.
