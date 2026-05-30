import argparse
import json
import re
from pathlib import Path


WEIRD_TOKEN_PATTERNS = [
    re.compile(r"H\d{4,}"),
    re.compile(r"/H\d{4,}"),
]

CHINESE_PATTERN = re.compile(r"[\u4e00-\u9fff]")


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\r", "\n")).strip()


def find_quality_issues(text: str) -> list[str]:
    issues = []
    normalized = normalize_text(text)

    if CHINESE_PATTERN.search(normalized):
        issues.append("contains_chinese")

    for pattern in WEIRD_TOKEN_PATTERNS:
        if pattern.search(normalized):
            issues.append("contains_weird_token")
            break

    return issues


def clean_records(records: list[dict]) -> tuple[list[dict], dict]:
    cleaned = []
    dropped = []

    for idx, row in enumerate(records):
        cleaned_row = {
            "input": normalize_text(row.get("input", "")),
            "output": normalize_text(row.get("output", "")),
        }

        issues = []
        if not cleaned_row["input"] or not cleaned_row["output"]:
            issues.append("empty_field")
        elif len(cleaned_row["input"]) < 5 or len(cleaned_row["output"]) < 5:
            issues.append("low_signal")

        issues.extend(find_quality_issues(f"{cleaned_row['input']} {cleaned_row['output']}"))
        if issues:
            dropped.append(
                {
                    "source_index": idx,
                    "issues": issues,
                    "input": cleaned_row["input"],
                }
            )
            continue

        cleaned.append(cleaned_row)

    report = {
        "original_count": len(records),
        "cleaned_count": len(cleaned),
        "dropped_count": len(dropped),
        "dropped": dropped,
    }
    return cleaned, report


def process_file(input_file: Path, output_file: Path, report_file: Path) -> dict:
    records = json.loads(input_file.read_text(encoding="utf-8-sig"))
    cleaned, report = clean_records(records)

    output_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.parent.mkdir(parents=True, exist_ok=True)

    output_file.write_text(json.dumps(cleaned, ensure_ascii=False, indent=2), encoding="utf-8")
    report_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "input_file": str(input_file),
        "output_file": str(output_file),
        "report_file": str(report_file),
        "original_count": report["original_count"],
        "cleaned_count": report["cleaned_count"],
        "dropped_count": report["dropped_count"],
    }


def main():
    parser = argparse.ArgumentParser(description="Clean translated QA data by dropping rows with obvious bad tokens or Chinese residue.")
    parser.add_argument("--input-file", required=True, help="Path to translated QA json file.")
    parser.add_argument("--output-file", required=True, help="Path to cleaned QA json file.")
    parser.add_argument("--report-file", required=True, help="Path to cleaning report json file.")
    args = parser.parse_args()

    summary = process_file(Path(args.input_file), Path(args.output_file), Path(args.report_file))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
