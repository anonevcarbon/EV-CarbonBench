import argparse
import json
import re
from collections import Counter
from pathlib import Path


NOISE_PATTERNS = [
    r"\b(?:copyright|all rights reserved|printed in|this edition first published|wiley also publishes)\b",
    r"\b(?:terms and conditions|creative commons license|registered office|po19 8sq)\b",
    r"\b(?:downloaded from|onlinelibrary|tsinghua university library|a john wiley & sons|john wiley & sons, ltd\.?|publication)\b",
    r"\b(?:isbn|printer|the right of the author|author of this work|cover design|set in|typeset by)\b",
    r"\b(?:contents|chapter\s+[a-z0-9]+|index|appendix)\b",
    r"\bpage\s+\d+\b",
    r"\b(?:december|january|february|march|april|may|june|july|august|september|october|november)\s+\d{1,2}\s+\d{4}\b",
    r"\by\s*et\s*to\s*come\b",
    r"\bjwst\d+\b",
]


def normalize_text(text: str) -> str:
    text = text.replace("\r", "\n")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def strip_leading_noise(text: str) -> str:
    text = normalize_text(text)
    segments = re.split(r"(?<=[\.\?!;:。！？；：])\s+", text)
    kept = []
    for segment in segments:
        lowered = segment.lower()
        if any(re.search(pattern, lowered, re.I) for pattern in NOISE_PATTERNS):
            continue
        if re.search(r"\b(?:[ivxlcdm]{1,8}|[a-z])\b$", segment.strip(), re.I) and len(segment) < 120:
            continue
        if len(segment) < 180 and re.search(r"\b(?:university|ltd|publication|doi|license)\b", lowered):
            continue
        if re.fullmatch(r"[\W\d_ ]{1,40}", segment):
            continue
        kept.append(segment.strip())
    return " ".join(kept).strip()


def canonical_output(text: str) -> str:
    text = normalize_text(text).lower()
    text = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", text)
    return text


def quality_score(item: dict) -> tuple:
    output = normalize_text(item["output"])
    input_text = normalize_text(item["input"])
    score_noise = sum(bool(re.search(pattern, output, re.I)) for pattern in NOISE_PATTERNS)
    score_length = len(output)
    score_question = len(input_text)
    return (-score_noise, score_length, score_question)


def clean_records(records: list[dict], max_variants_per_answer: int) -> tuple[list[dict], dict]:
    cleaned = []
    dropped = Counter()
    grouped = {}

    for item in records:
        output = strip_leading_noise(item["output"])
        if len(output) < 60:
            dropped["too_short_after_clean"] += 1
            continue

        if any(re.search(pattern, output, re.I) for pattern in NOISE_PATTERNS) and len(output) < 180:
            dropped["mostly_noise"] += 1
            continue

        normalized = canonical_output(output)
        if len(normalized) < 40:
            dropped["low_signal"] += 1
            continue

        candidate = {"input": normalize_text(item["input"]), "output": output}
        grouped.setdefault(normalized, []).append(candidate)

    for _, candidates in grouped.items():
        candidates.sort(key=quality_score, reverse=True)
        for candidate in candidates[:max_variants_per_answer]:
            cleaned.append(candidate)
        if len(candidates) > max_variants_per_answer:
            dropped["deduped_variants"] += len(candidates) - max_variants_per_answer

    return cleaned, dict(dropped)


def process_file(input_file: Path, output_file: Path, max_variants_per_answer: int) -> dict:
    with input_file.open("r", encoding="utf-8") as f:
        records = json.load(f)

    cleaned, stats = clean_records(records, max_variants_per_answer=max_variants_per_answer)

    with output_file.open("w", encoding="utf-8") as f:
        json.dump(cleaned, f, ensure_ascii=False, indent=2)

    return {
        "input_file": str(input_file),
        "output_file": str(output_file),
        "original_count": len(records),
        "cleaned_count": len(cleaned),
        "dropped": stats,
    }


def main():
    parser = argparse.ArgumentParser(description="Clean QA datasets by removing textbook noise and duplicated answers.")
    parser.add_argument("--input-dir", default="data/byd_subject_qa", help="Directory containing subject QA json files.")
    parser.add_argument("--output-dir", default="data/byd_subject_qa_cleaned", help="Directory for cleaned json files.")
    parser.add_argument("--max-variants-per-answer", type=int, default=3, help="Keep at most N question variants per normalized answer.")
    args = parser.parse_args()

    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    for input_file in sorted(input_dir.glob("*.json")):
        if input_file.name == "summary.json":
            continue
        output_file = output_dir / input_file.name
        summary = process_file(input_file, output_file, args.max_variants_per_answer)
        summaries.append(summary)
        print(f"{input_file.name}: {summary['original_count']} -> {summary['cleaned_count']}")

    summary_file = output_dir / "summary.json"
    with summary_file.open("w", encoding="utf-8") as f:
        json.dump(summaries, f, ensure_ascii=False, indent=2)
    print(f"Summary written to {summary_file}")


if __name__ == "__main__":
    main()
