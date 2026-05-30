import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Optional


SYSTEM_PROMPT = (
    "You are a careful technical exam solver. "
    "Use the retrieved context if it is helpful, but do not copy irrelevant details. "
    "Answer with the final answer in a machine-readable form.\n"
    "For multiple_choice_single: Final Answer: A\n"
    "For multiple_choice_multi: Final Answer: A,C\n"
    "For numeric: Final Answer: 1.23"
)

VISION_MODEL_TYPES = {
    "llava",
    "llava_next",
    "llava_next_video",
    "mllama",
    "qwen2_5_vl",
    "qwen2_vl",
    "qwen2_vl_text",
    "qwen3_vl",
}

TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+")


def load_benchmark(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("Benchmark file must be a JSON array.")
    return data


def normalize_text(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_PATTERN.findall(text)]


def build_qa_chunks(datasets: dict[str, list[dict[str, Any]]]) -> list[dict[str, str]]:
    chunks: list[dict[str, str]] = []
    for subject, rows in datasets.items():
        for row in rows:
            question = str(row.get("input", "")).strip()
            answer = str(row.get("output", "")).strip()
            if not question or not answer:
                continue
            text = f"Question: {question}\nAnswer: {answer}"
            chunks.append({"subject": subject, "text": text})
    return chunks


def build_textbook_chunks(datasets: dict[str, list[dict[str, Any]]]) -> list[dict[str, str]]:
    chunks: list[dict[str, str]] = []
    for subject, rows in datasets.items():
        for row in rows:
            content = str(row.get("output", "")).strip()
            if not content:
                continue
            text = content
            chunks.append({"subject": subject, "text": text})
    return chunks


def score_chunk(query_tokens: Counter[str], chunk_tokens: Counter[str]) -> float:
    overlap = sum(min(query_tokens[token], chunk_tokens[token]) for token in query_tokens)
    if overlap == 0:
        return 0.0
    norm = math.sqrt(sum(v * v for v in chunk_tokens.values())) or 1.0
    return overlap / norm


def retrieve_top_k(query: str, chunks: list[dict[str, str]], top_k: int = 3) -> list[dict[str, str]]:
    query_tokens = Counter(normalize_text(query))
    scored: list[tuple[float, int, dict[str, str]]] = []
    for index, chunk in enumerate(chunks):
        chunk_tokens = Counter(normalize_text(chunk["text"]))
        score = score_chunk(query_tokens, chunk_tokens)
        scored.append((score, index, chunk))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [chunk for _, _, chunk in scored[:top_k]]


def build_user_prompt(example: dict[str, Any]) -> str:
    parts = [
        f"Question ID: {example['id']}",
        f"Question Type: {example['type']}",
        f"Topic: {example['topic']} / {example['subtopic']}",
        f"Question:\n{example['question']}",
    ]
    options = example.get("options")
    if options:
        option_lines = ["Options:"]
        for key, value in options.items():
            option_lines.append(f"{key}. {value}")
        parts.append("\n".join(option_lines))
    parts.append("Reply with a line starting with 'Final Answer:'")
    return "\n\n".join(parts)


def build_user_prompt_with_context(example: dict[str, Any], retrieved_chunks: list[dict[str, str]]) -> str:
    parts: list[str] = []
    if retrieved_chunks:
        context_lines = ["Retrieved Context:"]
        for idx, chunk in enumerate(retrieved_chunks, start=1):
            context_lines.append(f"{idx}. [{chunk['subject']}] {chunk['text']}")
        parts.append("\n\n".join(context_lines))
    parts.append(build_user_prompt(example))
    return "\n\n".join(parts)


def parse_multiple_choice_answer(text: str) -> list[str]:
    letters = re.findall(r"\b([A-F])\b", text.upper())
    seen = []
    for letter in letters:
        if letter not in seen:
            seen.append(letter)
    return seen


def parse_numeric_answer(text: str) -> Optional[float]:
    matches = re.findall(r"[-+]?\d+(?:\.\d+)?", text)
    if not matches:
        return None
    return float(matches[-1])


def score_prediction(example: dict[str, Any], response: str) -> tuple[Any, bool]:
    qtype = example["type"]
    if qtype == "multiple_choice_single":
        parsed = parse_multiple_choice_answer(response)
        gold = list(example["answer"])
        return parsed, parsed[:1] == gold
    if qtype == "multiple_choice_multi":
        parsed = parse_multiple_choice_answer(response)
        gold = sorted(example["answer"])
        return parsed, sorted(parsed) == gold
    if qtype == "numeric":
        parsed = parse_numeric_answer(response)
        if parsed is None:
            return None, False
        gold = float(example["answer"])
        return parsed, abs(parsed - gold) <= 1e-3
    return None, False


def build_messages(example: dict[str, Any], retrieved_chunks: list[dict[str, str]]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt_with_context(example, retrieved_chunks)},
    ]


def get_model_loader_name(model_type: Optional[str]) -> str:
    if model_type in VISION_MODEL_TYPES:
        return "AutoModelForImageTextToText"
    return "AutoModelForCausalLM"


def load_model_and_tokenizer(base_model: str, adapter_path: Optional[str] = None):
    import torch
    from peft import PeftModel
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    config = AutoConfig.from_pretrained(base_model, trust_remote_code=True)
    model_loader = (
        AutoModelForImageTextToText
        if get_model_loader_name(getattr(config, "model_type", None)) == "AutoModelForImageTextToText"
        else AutoModelForCausalLM
    )
    model = model_loader.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model, tokenizer


def generate_one(model, tokenizer, example: dict[str, Any], retrieved_chunks: list[dict[str, str]], max_new_tokens: int) -> str:
    import torch

    messages = build_messages(example, retrieved_chunks)
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=1.0,
            top_p=1.0,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated = outputs[0][inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    base_correct = sum(1 for row in rows if row["base_correct"])
    lora_correct = sum(1 for row in rows if row["lora_correct"])
    by_type: dict[str, dict[str, Any]] = {}
    for row in rows:
        qtype = row["type"]
        item = by_type.setdefault(qtype, {"count": 0, "base_correct": 0, "lora_correct": 0})
        item["count"] += 1
        item["base_correct"] += int(row["base_correct"])
        item["lora_correct"] += int(row["lora_correct"])
    for item in by_type.values():
        item["base_accuracy"] = item["base_correct"] / item["count"] if item["count"] else 0.0
        item["lora_accuracy"] = item["lora_correct"] / item["count"] if item["count"] else 0.0
    return {
        "total_questions": total,
        "base_correct_count": base_correct,
        "lora_correct_count": lora_correct,
        "base_accuracy": base_correct / total if total else 0.0,
        "lora_accuracy": lora_correct / total if total else 0.0,
        "by_type": by_type,
    }


def load_json_list(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected JSON list in {path}")
    return data


def build_corpus(rag_source: str, qa_dir: Optional[str], textbook_path: Optional[str]) -> list[dict[str, str]]:
    if rag_source == "qa":
        if not qa_dir:
            raise ValueError("--qa-dir is required when --rag-source qa")
        qa_root = Path(qa_dir)
        datasets = {
            "thermo": load_json_list(str(qa_root / "thermo_all_cleaned.json")),
            "electrochem": load_json_list(str(qa_root / "electrochem_all_cleaned.json")),
            "vehicle": load_json_list(str(qa_root / "vehicle_all_cleaned.json")),
        }
        return build_qa_chunks(datasets)

    if rag_source == "textbook":
        if not textbook_path:
            raise ValueError("--textbook-path is required when --rag-source textbook")
        rows = load_json_list(textbook_path)
        datasets: dict[str, list[dict[str, Any]]] = {"thermo": [], "electrochem": [], "vehicle": []}
        for row in rows:
            category = str(row.get("category_en", "")).strip().lower()
            if category not in datasets:
                raise ValueError(
                    "Textbook rows must include category_en in "
                    "{thermo, electrochem, vehicle} for anonymous release."
                )
            datasets[category].append(row)
        return build_textbook_chunks(datasets)

    raise ValueError(f"Unsupported rag source: {rag_source}")


def run_comparison(
    benchmark: list[dict[str, Any]],
    corpus: list[dict[str, str]],
    base_model_path: str,
    adapter_path: str,
    output_dir: str,
    max_new_tokens: int,
    top_k: int,
) -> None:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    base_model, base_tokenizer = load_model_and_tokenizer(base_model_path)
    lora_model, lora_tokenizer = load_model_and_tokenizer(base_model_path, adapter_path=adapter_path)

    rows: list[dict[str, Any]] = []
    result_path = output_path / "results.jsonl"

    with open(result_path, "w", encoding="utf-8") as f:
        for example in benchmark:
            retrieved = retrieve_top_k(example["question"], corpus, top_k=top_k)
            base_response = generate_one(base_model, base_tokenizer, example, retrieved, max_new_tokens)
            base_pred, base_correct = score_prediction(example, base_response)

            lora_response = generate_one(lora_model, lora_tokenizer, example, retrieved, max_new_tokens)
            lora_pred, lora_correct = score_prediction(example, lora_response)

            row = {
                "id": example["id"],
                "source_question_number": example.get("source_question_number"),
                "topic": example.get("topic"),
                "subtopic": example.get("subtopic"),
                "type": example["type"],
                "question": example["question"],
                "options": example.get("options"),
                "gold_answer": example.get("answer"),
                "retrieved_context": retrieved,
                "base_response": base_response,
                "base_pred": base_pred,
                "base_correct": base_correct,
                "lora_response": lora_response,
                "lora_pred": lora_pred,
                "lora_correct": lora_correct,
            }
            rows.append(row)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = summarize(rows)
    with open(output_path / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-file", required=True)
    parser.add_argument("--base-model-path", required=True)
    parser.add_argument("--adapter-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--rag-source", choices=["qa", "textbook"], required=True)
    parser.add_argument("--qa-dir")
    parser.add_argument("--textbook-path")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    args = parser.parse_args()

    benchmark = load_benchmark(args.benchmark_file)
    corpus = build_corpus(args.rag_source, args.qa_dir, args.textbook_path)
    run_comparison(
        benchmark=benchmark,
        corpus=corpus,
        base_model_path=args.base_model_path,
        adapter_path=args.adapter_path,
        output_dir=args.output_dir,
        max_new_tokens=args.max_new_tokens,
        top_k=args.top_k,
    )


if __name__ == "__main__":
    main()
