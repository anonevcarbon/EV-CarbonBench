import argparse
import ast
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


def has_cjk(text: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff]", text or ""))


def build_rewrite_prompt(row: dict[str, Any], subject: str, terms: dict[str, str]) -> str:
    glossary = "\n".join(f"- {key}: {value}" for key, value in sorted(terms.items()))
    return (
        "Rewrite the following Chinese QA into exam-style English QA.\n"
        "Requirements:\n"
        "1. Preserve technical correctness.\n"
        "2. Preserve formulas, symbols, variables, acronyms, and units.\n"
        "3. Use concise exam-style English QA.\n"
        "4. Do not introduce new facts.\n"
        "5. Output JSON with exactly two keys: input_en and output_en.\n\n"
        f"Subject: {subject}\n"
        "Terminology glossary:\n"
        f"{glossary}\n\n"
        f"Question (ZH): {row['input']}\n"
        f"Answer (ZH): {row['output']}"
    )


def validate_rewritten_row(row: dict[str, Any]) -> list[str]:
    flags: list[str] = []
    required_keys = ["input_zh", "output_zh", "input_en", "output_en", "subject", "source_index"]
    for key in required_keys:
        if key not in row:
            flags.append(f"missing_{key}")

    input_en = row.get("input_en", "")
    output_en = row.get("output_en", "")

    if input_en and has_cjk(input_en):
        flags.append("cjk_in_input_en")
    if output_en and has_cjk(output_en):
        flags.append("cjk_in_output_en")

    if isinstance(output_en, str) and len(output_en.strip()) < 8:
        flags.append("short_output_en")

    if "\ufffd" in input_en or "\ufffd" in output_en:
        flags.append("replacement_char_present")

    return flags


def build_output_row(source: dict[str, Any], rewritten: dict[str, str], subject: str, source_index: int) -> dict[str, Any]:
    row = {
        "input_zh": source["input"],
        "output_zh": source["output"],
        "input_en": rewritten["input_en"],
        "output_en": rewritten["output_en"],
        "subject": subject,
        "source_index": source_index,
    }
    row["flags"] = validate_rewritten_row(row)
    return row


def summarize_flags(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counter: Counter[str] = Counter()
    for row in rows:
        counter.update(row.get("flags", []))

    return {
        "total": len(rows),
        "flag_counts": dict(counter),
    }


def load_terms(path: str) -> dict[str, str]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("Terminology file must be a JSON object.")
    return data


def load_rows(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("Input file must be a JSON array.")
    return data


def save_json(path: str, data: Any) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_existing_output(path: str) -> list[dict[str, Any]]:
    output_path = Path(path)
    if not output_path.exists():
        return []

    with open(output_path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("Existing output file must contain a JSON array.")
    return data


def load_existing_failures(path: str) -> list[dict[str, Any]]:
    report_path = Path(path)
    if not report_path.exists():
        return []

    with open(report_path, encoding="utf-8") as f:
        data = json.load(f)
    failures = data.get("failures", [])
    if not isinstance(failures, list):
        raise ValueError("Existing report file must contain a list under failures.")
    return failures


def extract_json_object(text: str) -> dict[str, str]:
    candidates: list[str] = []

    fenced_matches = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidates.extend(fenced_matches)

    all_matches = re.findall(r"\{.*?\}", text, re.DOTALL)
    candidates.extend(all_matches)

    if text.strip().startswith("{") and text.strip().endswith("}"):
        candidates.append(text.strip())

    seen: set[str] = set()
    ordered_candidates: list[str] = []
    for candidate in candidates:
        normalized = candidate.strip()
        if normalized and normalized not in seen:
            ordered_candidates.append(normalized)
            seen.add(normalized)

    if not ordered_candidates:
        raise ValueError("Model output does not contain a JSON object.")

    last_error: Exception | None = None
    for candidate in ordered_candidates:
        try:
            obj = json.loads(candidate)
        except json.JSONDecodeError as exc:
            last_error = exc
            try:
                obj = ast.literal_eval(candidate)
            except (ValueError, SyntaxError) as literal_exc:
                last_error = literal_exc
                continue

        if isinstance(obj, dict) and "input_en" in obj and "output_en" in obj:
            return {"input_en": obj["input_en"], "output_en": obj["output_en"]}

        last_error = ValueError("Model output missing input_en/output_en.")

    if last_error is not None:
        raise last_error
    raise ValueError("Model output does not contain a valid JSON object.")


def load_rewriter(model_path: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)
    return pipe


def rewrite_one(pipe, row: dict[str, Any], subject: str, terms: dict[str, str], max_new_tokens: int) -> dict[str, str]:
    prompt = build_rewrite_prompt(row, subject, terms)
    outputs = pipe(
        prompt,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=1.0,
        top_p=1.0,
    )
    generated_text = outputs[0]["generated_text"][len(prompt) :]
    return extract_json_object(generated_text)


def is_format_error(exc: Exception) -> bool:
    message = str(exc)
    return any(
        key in message
        for key in [
            "Model output does not contain a JSON object.",
            "Model output missing input_en/output_en.",
            "Expecting property name enclosed in double quotes",
            "Extra data",
        ]
    )


def rewrite_subject(
    model_path: str,
    input_file: str,
    output_file: str,
    report_file: str,
    terms_file: str,
    subject: str,
    max_new_tokens: int,
    save_every: int = 100,
    log_every: int = 25,
) -> None:
    terms = load_terms(terms_file)
    rows = load_rows(input_file)
    pipe = load_rewriter(model_path)

    rewritten_rows = load_existing_output(output_file)
    failures = load_existing_failures(report_file)
    start_index = len(rewritten_rows) + len(failures)

    def flush_progress(status: str) -> None:
        save_json(output_file, rewritten_rows)
        summary = summarize_flags(rewritten_rows)
        summary.update(
            {
                "subject": subject,
                "input_file": input_file,
                "output_file": output_file,
                "report_file": report_file,
                "failures": failures,
                "failure_count": len(failures),
                "success_count": len(rewritten_rows),
                "processed_count": len(rewritten_rows) + len(failures),
                "remaining_count": max(0, len(rows) - len(rewritten_rows) - len(failures)),
                "status": status,
            }
        )
        save_json(report_file, summary)

    if start_index > len(rows):
        raise ValueError("Existing output/report indicates more processed rows than source data.")

    print(
        f"Starting subject: {subject}. "
        f"Resuming from row {start_index} of {len(rows)}.",
        flush=True,
    )

    for idx, row in enumerate(rows[start_index:], start=start_index):
        try:
            rewritten = rewrite_one(pipe, row, subject, terms, max_new_tokens=max_new_tokens)
            rewritten_rows.append(build_output_row(row, rewritten, subject, idx))
        except Exception as exc:  # noqa: BLE001
            if is_format_error(exc):
                try:
                    rewritten = rewrite_one(pipe, row, subject, terms, max_new_tokens=max_new_tokens)
                    rewritten_rows.append(build_output_row(row, rewritten, subject, idx))
                    processed_count = len(rewritten_rows) + len(failures)
                    if processed_count % log_every == 0 or processed_count == len(rows):
                        print(
                            f"Processed {processed_count}/{len(rows)} rows for {subject}. "
                            f"Successes: {len(rewritten_rows)}. Failures: {len(failures)}.",
                            flush=True,
                        )

                    if processed_count % save_every == 0 or processed_count == len(rows):
                        flush_progress(status="in_progress" if processed_count < len(rows) else "completed")
                    continue
                except Exception as retry_exc:  # noqa: BLE001
                    failures.append({"source_index": idx, "error": str(retry_exc), "retry_attempted": True})
            else:
                failures.append({"source_index": idx, "error": str(exc)})

        processed_count = len(rewritten_rows) + len(failures)
        if processed_count % log_every == 0 or processed_count == len(rows):
            print(
                f"Processed {processed_count}/{len(rows)} rows for {subject}. "
                f"Successes: {len(rewritten_rows)}. Failures: {len(failures)}.",
                flush=True,
            )

        if processed_count % save_every == 0 or processed_count == len(rows):
            flush_progress(status="in_progress" if processed_count < len(rows) else "completed")

    flush_progress(status="completed")
    print(
        f"Completed subject: {subject}. "
        f"Successes: {len(rewritten_rows)}. Failures: {len(failures)}.",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--input-file", required=True)
    parser.add_argument("--output-file", required=True)
    parser.add_argument("--report-file", required=True)
    parser.add_argument("--terms-file", required=True)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=25)
    args = parser.parse_args()

    rewrite_subject(
        model_path=args.model_path,
        input_file=args.input_file,
        output_file=args.output_file,
        report_file=args.report_file,
        terms_file=args.terms_file,
        subject=args.subject,
        max_new_tokens=args.max_new_tokens,
        save_every=args.save_every,
        log_every=args.log_every,
    )


if __name__ == "__main__":
    main()
