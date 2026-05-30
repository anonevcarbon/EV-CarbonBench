# Anonymous Release for the First-Stage EV Technical Benchmark

This repository contains the first-stage benchmark, training configurations, evaluation scripts, and released raw data used in our EV-domain question answering experiments.

The release is prepared for anonymous peer review. Personal paths, local machine identifiers, and author metadata have been removed.

## Repository Layout

```text
anonymous-byd-benchmark/
├── data/
│   ├── benchmark/
│   ├── dataset_meta/
│   ├── qa_english/
│   ├── subject_qa_cleaned/
│   ├── subject_qa_cleaned_v2/
│   ├── subject_qa_raw/
│   └── textbooks/
├── docs/
├── scripts/
├── tests/
│   └── eval/
└── train/
    └── configs/
```

## Data Overview

The repository exposes three data layers:

1. `data/subject_qa_raw/`
   Raw subject-level QA files with English file names.
2. `data/qa_english/`
   English merged QA files used to construct train/validation/test splits.
3. `data/textbooks/`
   Textbook chunk data used for textbook-based retrieval augmentation.

### Subject File Mapping

| English file name | Subject |
| --- | --- |
| `thermodynamics_and_energy_systems.json` | Thermodynamics and Energy Systems |
| `electrochemistry_and_battery_modeling.json` | Electrochemistry and Battery Modeling |
| `vehicle_dynamics_and_energy_consumption_modeling.json` | Vehicle Dynamics and Energy Consumption Modeling |

## Benchmark Evaluation

The main benchmark file is:

```text
data/benchmark/benchmark_no_external_data.json
```

### Vanilla / Zero-CoT / Few-CoT

`benchmark_compare.py` supports multiple prompting modes through `--prompt-style`.

```bash
python scripts/benchmark_compare.py \
  --benchmark-file data/benchmark/benchmark_no_external_data.json \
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

### QA RAG / Textbook RAG

```bash
python scripts/benchmark_compare_rag.py \
  --benchmark-file data/benchmark/benchmark_no_external_data.json \
  --base-model-path /path/to/base-model \
  --adapter-path /path/to/lora-adapter \
  --output-dir outputs/eval_rag_qa \
  --rag-source qa \
  --qa-dir data/qa_english \
  --top-k 3 \
  --max-new-tokens 128
```

For textbook RAG:

```bash
python scripts/benchmark_compare_rag.py \
  --benchmark-file data/benchmark/benchmark_no_external_data.json \
  --base-model-path /path/to/base-model \
  --adapter-path /path/to/lora-adapter \
  --output-dir outputs/eval_rag_textbook \
  --rag-source textbook \
  --textbook-path data/textbooks/byd_textbooks_pretrain_cleaned.json \
  --top-k 3 \
  --max-new-tokens 128
```

## Training

This repository provides BYD-specific training configuration files under `train/configs/`.

Examples:

- `train/configs/qwen25_byd_qa_sft.yaml`
- `train/configs/glm4_byd_qa_sft.yaml`
- `train/configs/llama3_byd_qa_sft.yaml`
- `train/configs/yi15_byd_qa_sft.yaml`

These configuration files assume a LlamaFactory installation that provides `llamafactory-cli`.

Example:

```bash
llamafactory-cli train train/configs/qwen25_byd_qa_sft.yaml
```

## Building English Train/Validation/Test Splits

The training splits can be generated from the released English QA data:

```bash
python scripts/split_byd_qa_english_dataset.py \
  --input-dir data/qa_english \
  --output-dir data/byd_sft_en \
  --val-ratio 0.05 \
  --test-ratio 0.05 \
  --seed 42
```

This produces:

- `data/byd_sft_en/byd_en_all_train.json`
- `data/byd_sft_en/byd_en_all_val.json`
- `data/byd_sft_en/byd_en_all_test.json`

and a `dataset_info_patch.json` file that can be merged into a local `dataset_info.json`.

## Tests

Run the released evaluation tests with:

```bash
pytest tests/eval -q
```

## Notes

- The repository is intentionally minimal and only includes the first-stage benchmark assets needed for anonymous review and reproduction.
- Training configs use placeholder model paths and output paths. Update them locally before running experiments.
