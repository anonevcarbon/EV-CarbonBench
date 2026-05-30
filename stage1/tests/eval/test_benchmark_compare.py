import importlib.util
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "benchmark_compare.py"
SPEC = importlib.util.spec_from_file_location("benchmark_compare", SCRIPT_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)

build_user_prompt = MODULE.build_user_prompt
build_messages = MODULE.build_messages
parse_multiple_choice_answer = MODULE.parse_multiple_choice_answer
parse_numeric_answer = MODULE.parse_numeric_answer
score_prediction = MODULE.score_prediction
get_model_loader_name = MODULE.get_model_loader_name


def test_build_user_prompt_for_multiple_choice_question():
    example = {
        "id": 1,
        "question": "Which statements are true?",
        "type": "multiple_choice_multi",
        "options": {
            "A": "Option A",
            "B": "Option B",
        },
        "answer": ["A"],
        "topic": "battery_modeling",
        "subtopic": "esc_model",
    }

    prompt = build_user_prompt(example)

    assert "Question ID: 1" in prompt
    assert "Question Type: multiple_choice_multi" in prompt
    assert "Topic: battery_modeling / esc_model" in prompt
    assert "Question:\nWhich statements are true?" in prompt
    assert "Options:" in prompt
    assert "A. Option A" in prompt
    assert "B. Option B" in prompt
    assert "Final Answer:" in prompt


def test_parse_multiple_choice_answer_extracts_letters():
    assert parse_multiple_choice_answer("Final Answer: A, C") == ["A", "C"]
    assert parse_multiple_choice_answer("I choose B") == ["B"]


def test_parse_numeric_answer_extracts_last_number():
    assert parse_numeric_answer("Final Answer: 1.1") == 1.1
    assert parse_numeric_answer("The result is approximately 3.1415 volts.") == 3.1415


def test_score_prediction_for_multi_choice_exact_match():
    example = {"type": "multiple_choice_multi", "answer": ["A", "C"]}

    parsed, correct = score_prediction(example, "Final Answer: A, C")

    assert parsed == ["A", "C"]
    assert correct is True


def test_score_prediction_for_numeric_with_tolerance():
    example = {"type": "numeric", "answer": "1.1"}

    parsed, correct = score_prediction(example, "Final Answer: 1.1000")

    assert parsed == 1.1
    assert correct is True


def test_get_model_loader_name_uses_image_text_loader_for_vlm():
    assert get_model_loader_name("qwen2_5_vl") == "AutoModelForImageTextToText"
    assert get_model_loader_name("llava") == "AutoModelForImageTextToText"


def test_get_model_loader_name_uses_causal_lm_for_text_models():
    assert get_model_loader_name("qwen3") == "AutoModelForCausalLM"
    assert get_model_loader_name("llama") == "AutoModelForCausalLM"


def test_build_messages_uses_baseline_prompt_by_default():
    example = {
        "id": 1,
        "question": "What is 1 + 1?",
        "type": "numeric",
        "answer": "2",
        "topic": "math",
        "subtopic": "arithmetic",
    }

    messages = build_messages(example)

    assert len(messages) == 2
    assert "machine-readable form" in messages[0]["content"]
    assert "step-by-step" not in messages[0]["content"]


def test_build_messages_supports_cot_prompt_style():
    example = {
        "id": 2,
        "question": "What is 2 + 2?",
        "type": "numeric",
        "answer": "4",
        "topic": "math",
        "subtopic": "arithmetic",
    }

    messages = build_messages(example, prompt_style="cot")

    assert "step-by-step" in messages[0]["content"]
    assert "Final Answer:" in messages[0]["content"]


def test_build_messages_supports_concise_cot_prompt_style():
    example = {
        "id": 3,
        "question": "Select the best option.",
        "type": "multiple_choice_single",
        "answer": ["A"],
        "topic": "engineering",
        "subtopic": "qa",
    }

    messages = build_messages(example, prompt_style="concise-cot")

    assert "3-5 short reasoning steps" in messages[0]["content"]
    assert "Final Answer:" in messages[0]["content"]


def test_build_messages_supports_few_shot_cot_prompt_style():
    example = {
        "id": 4,
        "question": "Choose the best answer.",
        "type": "multiple_choice_single",
        "answer": ["B"],
        "topic": "engineering",
        "subtopic": "control",
        "options": {
            "A": "Option A",
            "B": "Option B",
            "C": "Option C",
            "D": "Option D",
        },
    }

    messages = build_messages(example, prompt_style="few-shot-cot")

    assert "Use the examples below as reasoning format references." in messages[0]["content"]
    assert "Example 1" in messages[0]["content"]
    assert "Question Type: multiple_choice_single" in messages[0]["content"]
    assert "Question Type: multiple_choice_multi" in messages[0]["content"]
    assert "Question Type: numeric" in messages[0]["content"]
    assert messages[1]["content"].startswith("Question ID: 4")
