import importlib.util
import json
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "split_byd_qa_english_dataset.py"
SPEC = importlib.util.spec_from_file_location("split_byd_qa_english_dataset", SCRIPT_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)

split_records = MODULE.split_records
build_dataset_info_patch = MODULE.build_dataset_info_patch


def test_split_records_preserves_total_count():
    rows = [{"input": f"q{i}", "output": f"a{i}"} for i in range(100)]

    train, val, test = split_records(rows, val_ratio=0.1, test_ratio=0.1, seed=42)

    assert len(train) + len(val) + len(test) == 100
    assert len(val) == 10
    assert len(test) == 10
    assert len(train) == 80


def test_build_dataset_info_patch_uses_english_output_dir():
    patch = build_dataset_info_patch("byd_sft_en")

    assert patch["byd_en_all_train"]["file_name"] == "byd_sft_en/byd_en_all_train.json"
    assert patch["byd_en_thermo_val"]["columns"] == {"prompt": "input", "response": "output"}


def test_dataset_info_patch_is_json_serializable(tmp_path):
    path = tmp_path / "dataset_info_patch.json"
    patch = build_dataset_info_patch("byd_sft_en")

    path.write_text(json.dumps(patch, ensure_ascii=False, indent=2), encoding="utf-8")

    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded["byd_en_vehicle_test"]["file_name"] == "byd_sft_en/byd_en_vehicle_test.json"
