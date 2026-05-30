# Data Documentation

All EV-CarbonBench data is hosted on Kaggle:
**https://www.kaggle.com/datasets/anonevbench26/ev-carbonbench**

This document describes the data layout, how to download it, and how to wire it into the Stage-1 and Stage-2 pipelines.

## 1. Download

```bash
pip install kaggle
# Configure your Kaggle API token at ~/.kaggle/kaggle.json
# See: https://www.kaggle.com/docs/api

kaggle datasets download -d anonevbench26/ev-carbonbench -p ./data --unzip
```

After unzipping you will have:

```
data/
├── README.md           # Kaggle-side dataset card
├── croissant.json      # Croissant 1.0 + RAI metadata
├── LICENSE             # CC-BY-4.0
├── stage1/
└── stage2/
```

## 2. Stage 1 — General-Domain QA + 209 Benchmark

```
data/stage1/
├── EV-CarbonData_stage1_30K_QA.json     # 30K supervised QA pairs (training)
└── EV-CarbonBench-stage1-209.json       # 209 expert-curated evaluation items
```

Three subjects are covered:
- Thermodynamics and Energy Systems
- Electrochemistry and Battery Modeling
- Vehicle Dynamics and Energy Consumption Modeling

### Wiring into Stage-1 code

Point `--benchmark-file` / `--qa-dir` / `--textbook-path` in `stage1/scripts/*.py` at the corresponding sub-paths of `data/stage1/`.

## 3. Stage 2 — Real-World Multimodal Data

```
data/stage2/
├── trip_rows/                # 1,044 trip CSVs, ~1.8 M rows × 92 cols
│   └── BUS_00X/
│       ├── BUS_00X_trip_NNNN.csv
│       ├── BUS_00X_road_info.csv
│       └── BUS_00X_weather_info.csv
├── images/
│   ├── satellite/BUS_00X/*.png
│   ├── landuse/BUS_00X/*.png
│   ├── roadnet/BUS_00X/*.png
│   └── terrain/BUS_00X/*.png
├── splits/
│   ├── train_trip_ids.txt    # 70 %
│   ├── dev_trip_ids.txt      # 10 %
│   └── test_trip_ids.txt     # 20 %
└── samples/                  # 5-trip preview
```

**Anonymization** — All 10 buses are released with anonymous IDs `BUS_001` through `BUS_010`. Original Vehicle Identification Numbers (VINs) are retained only by the dataset authors.

**Telemetry schema** — 92 columns including:
- Vehicle dynamics: speed, mileage, gear
- Battery: total voltage / current / SOC / cell min-max / temperatures / insulation resistance
- Motor: state, RPM, torque, controller voltage / current, temperature
- Geographic: longitude, latitude (WGS-84), road segment, district
- Weather: temperature_c, humidity_pct, wind_speed_kmh, precipitation_mm, ...
- Road context: dominant road type, average speed limit, road-class proportions

### Wiring into Stage-2 code

Edit `stage2/config.py`:

```python
DATA_ROOT = "../data/stage2"   # relative to stage2/, or use an absolute path
```

## 4. Croissant Metadata

A Croissant 1.0 metadata file with full Responsible-AI fields is shipped at the root of the Kaggle dataset (`croissant.json`). It can be inspected with the MLCommons Croissant Checker:
https://huggingface.co/spaces/JoaquinVanschoren/croissant-checker

## 5. License

- **Data**: Creative Commons Attribution 4.0 International (CC-BY-4.0).
- **Code** (this repository): MIT License.

If you use EV-CarbonBench, please cite the NeurIPS 2026 paper (BibTeX entry in the root README).
