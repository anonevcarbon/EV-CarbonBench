import argparse
import json
import re
from pathlib import Path
from typing import Any, Optional


SYSTEM_PROMPT = (
    "You are a careful technical exam solver. "
    "Answer with the final answer in a machine-readable form.\n"
    "For multiple_choice_single: Final Answer: A\n"
    "For multiple_choice_multi: Final Answer: A,C\n"
    "For numeric: Final Answer: 1.23"
)

COT_SYSTEM_PROMPT = (
    "You are a careful technical exam solver. "
    "Think step-by-step before giving the final answer. "
    "After your reasoning, answer with the final answer in a machine-readable form.\n"
    "For multiple_choice_single: Final Answer: A\n"
    "For multiple_choice_multi: Final Answer: A,C\n"
    "For numeric: Final Answer: 1.23"
)

CONCISE_COT_SYSTEM_PROMPT = (
    "You are a careful technical exam solver. "
    "Use 3-5 short reasoning steps before giving the final answer. "
    "After your reasoning, answer with the final answer in a machine-readable form.\n"
    "For multiple_choice_single: Final Answer: A\n"
    "For multiple_choice_multi: Final Answer: A,C\n"
    "For numeric: Final Answer: 1.23"
)

FEW_SHOT_COT_EXAMPLES = """Example 1
Question Type: multiple_choice_single
Question:
For a first-order thermal model, which parameter mainly determines how fast the temperature approaches steady state?

Options:
A. Thermal resistance only
B. Thermal time constant
C. Ambient temperature only
D. Measurement noise

Reasoning:
1. The speed of approach to steady state is governed by system dynamics.
2. In a first-order thermal model, the key dynamic quantity is the thermal time constant.
3. Thermal resistance affects the steady-state relation, but the time constant determines response speed.

Final Answer: B

Example 2
Question Type: multiple_choice_multi
Question:
Which statements about battery state estimation are generally correct?

Options:
A. Sensor noise can affect the estimation result.
B. Model mismatch can introduce estimation error.
C. The estimator never depends on current measurements.
D. Temperature variation can influence estimation accuracy.

Reasoning:
1. State estimation depends on measurements and model assumptions.
2. Sensor noise affects measured signals, so A is correct.
3. Model mismatch causes bias or error, so B is correct.
4. Temperature changes battery behavior, so D is correct.
5. Current measurements are often important, so C is incorrect.

Final Answer: A,B,D

Example 3
Question Type: numeric
Question:
A battery pack has a nominal voltage of 320 V and delivers 50 A. What is the electrical power in kW?

Reasoning:
1. Electrical power is P = U * I.
2. Substitute the values: 320 * 50 = 16000 W.
3. Convert watts to kilowatts: 16000 W = 16 kW.

Final Answer: 16
"""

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


def load_benchmark(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("Benchmark file must be a JSON array.")

    return data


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


def get_system_prompt(prompt_style: str) -> str:
    if prompt_style == "cot":
        return COT_SYSTEM_PROMPT
    if prompt_style == "concise-cot":
        return CONCISE_COT_SYSTEM_PROMPT
    if prompt_style == "few-shot-cot":
        return (
            "You are a careful technical exam solver. "
            "Use the examples below as reasoning format references. "
            "For the actual question, give a short step-by-step explanation and end with a machine-readable final answer.\n"
            "For multiple_choice_single: Final Answer: A\n"
            "For multiple_choice_multi: Final Answer: A,C\n"
            "For numeric: Final Answer: 1.23\n\n"
            f"{FEW_SHOT_COT_EXAMPLES}"
        )
    return SYSTEM_PROMPT


def build_messages(example: dict[str, Any], prompt_style: str = "baseline") -> list[dict[str, str]]:
    return [
        {"role": "system", "content": get_system_prompt(prompt_style)},
        {"role": "user", "content": build_user_prompt(example)},
    ]


def get_model_loader_name(model_type: Optional[str]) -> str:
    if model_type in VISION_MODEL_TYPES:
        return "AutoModelForImageTextToText"
    return "AutoModelForCausalLM"


def load_model_and_tokenizer(base_model: str, adapter_path: Optional[str] = None):
    import torch
    from peft import PeftModel
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoTokenizer,
    )

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    config = AutoConfig.from_pretrained(base_model, trust_remote_code=True)
    model_loader_name = get_model_loader_name(getattr(config, "model_type", None))
    model_loader = (
        AutoModelForImageTextToText
        if model_loader_name == "AutoModelForImageTextToText"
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


def generate_one(
    model,
    tokenizer,
    example: dict[str, Any],
    max_new_tokens: int,
    prompt_style: str = "baseline",
) -> str:
    import torch

    messages = build_messages(example, prompt_style=prompt_style)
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


def run_comparison(
    benchmark: list[dict[str, Any]],
    base_model_path: str,
    adapter_path: str,
    output_dir: str,
    max_new_tokens: int,
    prompt_style: str = "baseline",
) -> None:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    base_model, base_tokenizer = load_model_and_tokenizer(base_model_path)
    lora_model, lora_tokenizer = load_model_and_tokenizer(base_model_path, adapter_path=adapter_path)

    rows: list[dict[str, Any]] = []
    result_path = output_path / "results.jsonl"

    with open(result_path, "w", encoding="utf-8") as f:
        for example in benchmark:
            base_response = generate_one(
                base_model,
                base_tokenizer,
                example,
                max_new_tokens,
                prompt_style=prompt_style,
            )
            base_pred, base_correct = score_prediction(example, base_response)

            lora_response = generate_one(
                lora_model,
                lora_tokenizer,
                example,
                max_new_tokens,
                prompt_style=prompt_style,
            )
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
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument(
        "--prompt-style",
        choices=["baseline", "cot", "concise-cot", "few-shot-cot"],
        default="baseline",
    )
    args = parser.parse_args()

    benchmark = load_benchmark(args.benchmark_file)
    run_comparison(
        benchmark=benchmark,
        base_model_path=args.base_model_path,
        adapter_path=args.adapter_path,
        output_dir=args.output_dir,
        max_new_tokens=args.max_new_tokens,
        prompt_style=args.prompt_style,
    )


if __name__ == "__main__":
    main()
