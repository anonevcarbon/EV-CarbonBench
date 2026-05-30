import argparse
import json
import re
from collections import Counter
from pathlib import Path


NOISE_PATTERNS = [
    r"\b(?:copyright|all rights reserved|printed in|this edition first published|registered office)\b",
    r"\b(?:terms and conditions|creative commons license|downloaded from|onlinelibrary|tsinghua university library)\b",
    r"\b(?:john wiley & sons|publication|isbn|printer|cover design|typeset by)\b",
    r"\b(?:contents|appendix|index)\b",
    r"\bpage\s+\d+\b",
    r"\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2}\s+\d{4}\b",
    r"\by\s*et\s*to\s*come\b",
    r"\bjwst\d+\b",
]


def normalize_text(text: str) -> str:
    text = text.replace("\r", "\n")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def is_noise(text: str) -> bool:
    lowered = text.lower()
    if any(re.search(pattern, lowered, re.I) for pattern in NOISE_PATTERNS):
        return True
    if len(text) < 120 and re.search(r"\b(?:university|ltd|publication|license|doi)\b", lowered):
        return True
    return False


def canonical_text(text: str) -> str:
    text = normalize_text(text).lower()
    text = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", text)
    return text


def clean_chunk(text: str) -> str:
    segments = re.split(r"(?<=[\.\?!;:。！？；：])\s+", normalize_text(text))
    kept = []
    for segment in segments:
        if not segment.strip():
            continue
        if is_noise(segment):
            continue
        kept.append(segment.strip())
    return " ".join(kept).strip()


def main():
    parser = argparse.ArgumentParser(description="Clean textbook chunks before QA generation.")
    parser.add_argument("--input-file", default="data/byd_textbooks_pretrain.json")
    parser.add_argument("--output-file", default="data/byd_textbooks_pretrain_cleaned.json")
    args = parser.parse_args()

    input_file = Path(args.input_file).resolve()
    output_file = Path(args.output_file).resolve()

    with input_file.open("r", encoding="utf-8") as f:
        data = json.load(f)

    cleaned = []
    dropped = Counter()
    seen = set()

    for item in data:
        new_item = dict(item)
        new_output = clean_chunk(item["output"])
        if len(new_output) < 120:
            dropped["too_short_after_clean"] += 1
            continue

        canon = canonical_text(new_output)
        if len(canon) < 80:
            dropped["low_signal"] += 1
            continue

        key = (item["category"], canon)
        if key in seen:
            dropped["duplicate_chunk"] += 1
            continue

        seen.add(key)
        new_item["output"] = new_output
        new_item["char_count"] = len(new_output)
        cleaned.append(new_item)

    with output_file.open("w", encoding="utf-8") as f:
        json.dump(cleaned, f, ensure_ascii=False, indent=2)

    summary = {
        "input_file": str(input_file),
        "output_file": str(output_file),
        "original_count": len(data),
        "cleaned_count": len(cleaned),
        "dropped": dict(dropped),
    }
    summary_file = output_file.with_name(f"{output_file.stem}_summary.json")
    with summary_file.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"{len(data)} -> {len(cleaned)}")
    print(f"Summary written to {summary_file}")


if __name__ == "__main__":
    main()
