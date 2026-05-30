import importlib.util
import json
from pathlib import Path
from typing import Any


SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "rewrite_byd_qa_exam_english.py"
SPEC = importlib.util.spec_from_file_location("rewrite_byd_qa_exam_english", SCRIPT_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)

build_output_row = MODULE.build_output_row
build_rewrite_prompt = MODULE.build_rewrite_prompt
extract_json_object = MODULE.extract_json_object
has_cjk = MODULE.has_cjk
rewrite_subject = MODULE.rewrite_subject
summarize_flags = MODULE.summarize_flags
validate_rewritten_row = MODULE.validate_rewritten_row

RUN_ALL_PATH = Path(__file__).resolve().parents[2] / "scripts" / "run_byd_qa_exam_english_all.py"
RUN_ALL_SPEC = importlib.util.spec_from_file_location("run_byd_qa_exam_english_all", RUN_ALL_PATH)
RUN_ALL_MODULE = importlib.util.module_from_spec(RUN_ALL_SPEC)
assert RUN_ALL_SPEC.loader is not None
RUN_ALL_SPEC.loader.exec_module(RUN_ALL_MODULE)

SUBJECTS = RUN_ALL_MODULE.SUBJECTS
ELECTROCHEM = "\u7535\u5316\u5b66\u4e0e\u7535\u6c60\u5efa\u6a21"
THERMO = "\u70ed\u529b\u5b66\u4e0e\u80fd\u91cf\u7cfb\u7edf"
VEHICLE = "\u8f66\u8f86\u52a8\u529b\u5b66\u4e0e\u80fd\u8017\u5efa\u6a21"


def test_terms_file_contains_required_entries():
    terms = json.loads(Path("data/dataset_meta/byd_exam_english_terms.json").read_text(encoding="utf-8"))
    assert terms["SOC"] == "state of charge (SOC)"
    assert terms["SOH"] == "state of health (SOH)"
    assert terms["OCV"] == "open-circuit voltage (OCV)"
    assert terms["ESC"] == "enhanced self-correcting (ESC) model"


def test_build_rewrite_prompt_mentions_exam_style_and_terms():
    row = {"input": "\u4ec0\u4e48\u662fOCV\uff1f", "output": "OCV\u662f\u5f00\u8def\u7535\u538b\u3002"}
    terms = {"OCV": "open-circuit voltage (OCV)"}
    prompt = build_rewrite_prompt(row, ELECTROCHEM, terms)
    assert "exam-style English QA" in prompt
    assert "open-circuit voltage (OCV)" in prompt
    assert "Question (ZH): \u4ec0\u4e48\u662fOCV\uff1f" in prompt


def test_has_cjk_detects_chinese_characters():
    assert has_cjk("\u5f00\u8def\u7535\u538b") is True
    assert has_cjk("open-circuit voltage") is False


def test_validate_rewritten_row_accepts_minimal_valid_row():
    row = {
        "input_zh": "\u4ec0\u4e48\u662fOCV\uff1f",
        "output_zh": "OCV\u662f\u5f00\u8def\u7535\u538b\u3002",
        "input_en": "What is OCV?",
        "output_en": "OCV is the open-circuit voltage.",
        "subject": ELECTROCHEM,
        "source_index": 0,
    }
    flags = validate_rewritten_row(row)
    assert flags == []


def test_build_output_row_keeps_traceability_fields():
    source = {"input": "source_question", "output": "source_answer"}
    rewritten = {
        "input_en": "What is the battery model?",
        "output_en": "The battery model describes the cell dynamics.",
    }
    row = build_output_row(source, rewritten, ELECTROCHEM, 3)
    assert row["input_zh"] == "source_question"
    assert row["output_zh"] == "source_answer"
    assert row["input_en"] == "What is the battery model?"
    assert row["output_en"] == "The battery model describes the cell dynamics."
    assert row["subject"] == ELECTROCHEM
    assert row["source_index"] == 3
    assert row["flags"] == []


def test_summarize_flags_counts_report_fields():
    rows = [
        {"flags": []},
        {"flags": ["cjk_in_input_en", "short_output_en"]},
        {"flags": ["short_output_en"]},
    ]
    summary = summarize_flags(rows)
    assert summary["total"] == 3
    assert summary["flag_counts"]["short_output_en"] == 2
    assert summary["flag_counts"]["cjk_in_input_en"] == 1


def test_subject_order_is_fixed_for_three_subjects():
    assert SUBJECTS == [ELECTROCHEM, THERMO, VEHICLE]


def test_extract_json_object_accepts_code_fence_and_extra_text():
    text = """Here is the result.

```json
{"input_en": "What is OCV?", "output_en": "OCV is the open-circuit voltage."}
```

Done.
"""
    result = extract_json_object(text)
    assert result["input_en"] == "What is OCV?"
    assert result["output_en"] == "OCV is the open-circuit voltage."


def test_extract_json_object_accepts_single_quoted_python_dict():
    text = "{'input_en': 'What is SOC?', 'output_en': 'SOC is the state of charge.'}"
    result = extract_json_object(text)
    assert result["input_en"] == "What is SOC?"
    assert result["output_en"] == "SOC is the state of charge."


def test_rewrite_subject_flushes_partial_results_and_logs_progress(tmp_path, monkeypatch, capsys):
    input_rows = [{"input": f"source_question_{i}", "output": f"source_answer_{i}"} for i in range(5)]
    input_file = tmp_path / "input.json"
    output_file = tmp_path / "output.json"
    report_file = tmp_path / "report.json"
    terms_file = tmp_path / "terms.json"
    input_file.write_text(json.dumps(input_rows, ensure_ascii=False), encoding="utf-8")
    terms_file.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(MODULE, "load_rewriter", lambda model_path: object())

    def fake_rewrite_one(pipe: Any, row: dict[str, Any], subject: str, terms: dict[str, str], max_new_tokens: int) -> dict[str, str]:
        idx = int(row["input"].replace("source_question_", ""))
        if idx == 3:
            raise RuntimeError("synthetic failure")
        return {"input_en": f"Question {idx}?", "output_en": f"Answer {idx}."}

    monkeypatch.setattr(MODULE, "rewrite_one", fake_rewrite_one)

    rewrite_subject(
        model_path="dummy",
        input_file=str(input_file),
        output_file=str(output_file),
        report_file=str(report_file),
        terms_file=str(terms_file),
        subject=ELECTROCHEM,
        max_new_tokens=32,
        save_every=2,
        log_every=2,
    )

    written_rows = json.loads(output_file.read_text(encoding="utf-8"))
    report = json.loads(report_file.read_text(encoding="utf-8"))
    captured = capsys.readouterr()

    assert len(written_rows) == 4
    assert report["status"] == "completed"
    assert report["success_count"] == 4
    assert report["failure_count"] == 1
    assert report["processed_count"] == 5
    assert "Processed 2/5 rows" in captured.out
    assert "Processed 4/5 rows" in captured.out


def test_rewrite_subject_retries_format_failures_once(tmp_path, monkeypatch):
    input_rows = [{"input": "source_question_0", "output": "source_answer_0"}]
    input_file = tmp_path / "input.json"
    output_file = tmp_path / "output.json"
    report_file = tmp_path / "report.json"
    terms_file = tmp_path / "terms.json"
    input_file.write_text(json.dumps(input_rows, ensure_ascii=False), encoding="utf-8")
    terms_file.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(MODULE, "load_rewriter", lambda model_path: object())
    attempts = {"count": 0}

    def fake_rewrite_one(pipe: Any, row: dict[str, Any], subject: str, terms: dict[str, str], max_new_tokens: int) -> dict[str, str]:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise ValueError("Model output does not contain a JSON object.")
        return {"input_en": "Question 0?", "output_en": "Answer 0."}

    monkeypatch.setattr(MODULE, "rewrite_one", fake_rewrite_one)

    rewrite_subject(
        model_path="dummy",
        input_file=str(input_file),
        output_file=str(output_file),
        report_file=str(report_file),
        terms_file=str(terms_file),
        subject=ELECTROCHEM,
        max_new_tokens=32,
        save_every=1,
        log_every=1,
    )

    written_rows = json.loads(output_file.read_text(encoding="utf-8"))
    report = json.loads(report_file.read_text(encoding="utf-8"))

    assert attempts["count"] == 2
    assert len(written_rows) == 1
    assert report["failure_count"] == 0


def test_rewrite_subject_resumes_from_existing_output(tmp_path, monkeypatch):
    input_rows = [{"input": f"source_question_{i}", "output": f"source_answer_{i}"} for i in range(4)]
    input_file = tmp_path / "input.json"
    output_file = tmp_path / "output.json"
    report_file = tmp_path / "report.json"
    terms_file = tmp_path / "terms.json"
    input_file.write_text(json.dumps(input_rows, ensure_ascii=False), encoding="utf-8")
    terms_file.write_text("{}", encoding="utf-8")

    existing_rows = [
        {
            "input_zh": "source_question_0",
            "output_zh": "source_answer_0",
            "input_en": "Question 0?",
            "output_en": "Answer 0.",
            "subject": ELECTROCHEM,
            "source_index": 0,
            "flags": [],
        },
        {
            "input_zh": "source_question_1",
            "output_zh": "source_answer_1",
            "input_en": "Question 1?",
            "output_en": "Answer 1.",
            "subject": ELECTROCHEM,
            "source_index": 1,
            "flags": [],
        },
    ]
    output_file.write_text(json.dumps(existing_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    report_file.write_text(
        json.dumps(
            {
                "status": "in_progress",
                "success_count": 2,
                "failure_count": 0,
                "processed_count": 2,
                "failures": [],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(MODULE, "load_rewriter", lambda model_path: object())
    seen_inputs: list[str] = []

    def fake_rewrite_one(pipe: Any, row: dict[str, Any], subject: str, terms: dict[str, str], max_new_tokens: int) -> dict[str, str]:
        seen_inputs.append(row["input"])
        idx = int(row["input"].replace("source_question_", ""))
        return {"input_en": f"Question {idx}?", "output_en": f"Answer {idx}."}

    monkeypatch.setattr(MODULE, "rewrite_one", fake_rewrite_one)

    rewrite_subject(
        model_path="dummy",
        input_file=str(input_file),
        output_file=str(output_file),
        report_file=str(report_file),
        terms_file=str(terms_file),
        subject=ELECTROCHEM,
        max_new_tokens=32,
        save_every=1,
        log_every=1,
    )

    written_rows = json.loads(output_file.read_text(encoding="utf-8"))
    report = json.loads(report_file.read_text(encoding="utf-8"))

    assert seen_inputs == ["source_question_2", "source_question_3"]
    assert len(written_rows) == 4
    assert report["status"] == "completed"
    assert report["processed_count"] == 4
