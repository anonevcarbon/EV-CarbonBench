# -*- coding: utf-8 -*-
import argparse
import json
import random
from pathlib import Path


SUBJECT_FILES = {
    "thermo": "thermo_all_cleaned.json",
    "electrochem": "electrochem_all_cleaned.json",
    "vehicle": "vehicle_all_cleaned.json",
}


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def split_records(records, val_ratio: float, test_ratio: float, seed: int):
    records = list(records)
    rng = random.Random(seed)
    rng.shuffle(records)

    total = len(records)
    test_count = int(total * test_ratio)
    val_count = int(total * val_ratio)
    train_count = total - val_count - test_count
    return (
        records[:train_count],
        records[train_count : train_count + val_count],
        records[train_count + val_count :],
    )


def build_dataset_info_patch(output_dir_name: str) -> dict[str, dict[str, object]]:
    patch = {
        "byd_en_all_train": {"file_name": f"{output_dir_name}/byd_en_all_train.json", "columns": {"prompt": "input", "response": "output"}},
        "byd_en_all_val": {"file_name": f"{output_dir_name}/byd_en_all_val.json", "columns": {"prompt": "input", "response": "output"}},
        "byd_en_all_test": {"file_name": f"{output_dir_name}/byd_en_all_test.json", "columns": {"prompt": "input", "response": "output"}},
    }
    for subject in SUBJECT_FILES:
        patch[f"byd_en_{subject}_train"] = {
            "file_name": f"{output_dir_name}/byd_en_{subject}_train.json",
            "columns": {"prompt": "input", "response": "output"},
        }
        patch[f"byd_en_{subject}_val"] = {
            "file_name": f"{output_dir_name}/byd_en_{subject}_val.json",
            "columns": {"prompt": "input", "response": "output"},
        }
        patch[f"byd_en_{subject}_test"] = {
            "file_name": f"{output_dir_name}/byd_en_{subject}_test.json",
            "columns": {"prompt": "input", "response": "output"},
        }
    return patch


def main():
    parser = argparse.ArgumentParser(description="Split merged English BYD QA datasets into train/val/test.")
    parser.add_argument("--input-dir", required=True, help="Directory containing thermo/electrochem/vehicle merged English JSON files.")
    parser.add_argument("--output-dir", default="data/byd_sft_en")
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--test-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    merged = {"train": [], "val": [], "test": []}
    summary = {}

    for key, filename in SUBJECT_FILES.items():
        source = input_dir / filename
        if not source.exists():
            raise FileNotFoundError(f"Missing dataset file: {source}")

        records = load_json(source)
        train, val, test = split_records(records, args.val_ratio, args.test_ratio, args.seed)

        dump_json(output_dir / f"byd_en_{key}_train.json", train)
        dump_json(output_dir / f"byd_en_{key}_val.json", val)
        dump_json(output_dir / f"byd_en_{key}_test.json", test)

        merged["train"].extend(train)
        merged["val"].extend(val)
        merged["test"].extend(test)

        summary[key] = {
            "source_file": f"{input_dir.name}/{filename}",
            "total": len(records),
            "train": len(train),
            "val": len(val),
            "test": len(test),
        }

    dump_json(output_dir / "byd_en_all_train.json", merged["train"])
    dump_json(output_dir / "byd_en_all_val.json", merged["val"])
    dump_json(output_dir / "byd_en_all_test.json", merged["test"])

    summary["merged"] = {
        "train": len(merged["train"]),
        "val": len(merged["val"]),
        "test": len(merged["test"]),
    }
    dump_json(output_dir / "split_summary.json", summary)

    dataset_info_patch = build_dataset_info_patch(output_dir.name)
    dump_json(output_dir / "dataset_info_patch.json", dataset_info_patch)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
