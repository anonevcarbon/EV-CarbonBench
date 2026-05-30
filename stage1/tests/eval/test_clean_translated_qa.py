import importlib.util
import json
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "clean_translated_qa.py"
SPEC = importlib.util.spec_from_file_location("clean_translated_qa", SCRIPT_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)

find_quality_issues = MODULE.find_quality_issues
clean_records = MODULE.clean_records
process_file = MODULE.process_file


def test_find_quality_issues_flags_weird_tokens_and_chinese_residue():
    assert "contains_weird_token" in find_quality_issues(
        "The formula is qmax /H11005Ccr hfg."
    )
    assert "contains_chinese" in find_quality_issues(
        "The heat transfer coefficient is \u4f20\u70ed\u7cfb\u6570."
    )


def test_clean_records_keeps_valid_rows_and_drops_bad_rows():
    rows = [
        {"input": "What is OCV?", "output": "OCV is the open-circuit voltage."},
        {"input": "Bad token row", "output": "The formula is Nu /H11005/H11005."},
        {"input": "Chinese residue row", "output": "This answer still contains \u4e2d\u6587."},
    ]

    cleaned, report = clean_records(rows)

    assert cleaned == [{"input": "What is OCV?", "output": "OCV is the open-circuit voltage."}]
    assert report["original_count"] == 3
    assert report["cleaned_count"] == 1
    assert report["dropped_count"] == 2
    assert report["dropped"][0]["issues"] == ["contains_weird_token"]
    assert report["dropped"][1]["issues"] == ["contains_chinese"]


def test_clean_records_drops_empty_and_low_signal_rows():
    rows = [
        {"input": "Question 1", "output": ""},
        {"input": "Q", "output": "A"},
        {"input": "What is OCV?", "output": "OCV is the open-circuit voltage."},
    ]

    cleaned, report = clean_records(rows)

    assert cleaned == [{"input": "What is OCV?", "output": "OCV is the open-circuit voltage."}]
    dropped_issues = [item["issues"][0] for item in report["dropped"]]
    assert dropped_issues == ["empty_field", "low_signal"]


def test_process_file_writes_cleaned_output_and_report(tmp_path):
    input_file = tmp_path / "sample_en.json"
    output_file = tmp_path / "sample_en_cleaned.json"
    report_file = tmp_path / "sample_en_report.json"

    input_rows = [
        {"input": "Question 1", "output": "Answer 1."},
        {"input": "Question 2", "output": "Answer with H11005 token."},
    ]
    input_file.write_text(json.dumps(input_rows, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = process_file(input_file, output_file, report_file)

    cleaned_rows = json.loads(output_file.read_text(encoding="utf-8"))
    report = json.loads(report_file.read_text(encoding="utf-8"))

    assert cleaned_rows == [{"input": "Question 1", "output": "Answer 1."}]
    assert report["dropped_count"] == 1
    assert report["dropped"][0]["source_index"] == 1
    assert summary["cleaned_count"] == 1
