import importlib.util
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "benchmark_compare_rag.py"
SPEC = importlib.util.spec_from_file_location("benchmark_compare_rag", SCRIPT_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)

build_qa_chunks = MODULE.build_qa_chunks
build_textbook_chunks = MODULE.build_textbook_chunks
retrieve_top_k = MODULE.retrieve_top_k
build_user_prompt_with_context = MODULE.build_user_prompt_with_context


def test_build_qa_chunks_uses_question_and_answer_text():
    chunks = build_qa_chunks(
        {
            "thermo": [
                {"input": "What is heat transfer?", "output": "It is energy transfer due to temperature difference."}
            ]
        }
    )

    assert len(chunks) == 1
    assert chunks[0]["subject"] == "thermo"
    assert "Question: What is heat transfer?" in chunks[0]["text"]
    assert "Answer: It is energy transfer due to temperature difference." in chunks[0]["text"]


def test_build_textbook_chunks_uses_output_content():
    chunks = build_textbook_chunks(
        {
            "vehicle": [
                {
                    "instruction": "learn vehicle dynamics",
                    "input": "Textbook: vehicle-book\nPages: 1-1\nContent: traction notes",
                    "output": "Slip ratio affects traction and stability.",
                }
            ]
        }
    )

    assert len(chunks) == 1
    assert chunks[0]["subject"] == "vehicle"
    assert "Slip ratio affects traction and stability." in chunks[0]["text"]


def test_retrieve_top_k_returns_most_relevant_chunks():
    chunks = [
        {"subject": "thermo", "text": "thermal conduction equation boundary condition"},
        {"subject": "vehicle", "text": "tire slip ratio traction coefficient"},
        {"subject": "electrochem", "text": "battery soc voltage estimation"},
    ]

    top = retrieve_top_k("How does slip ratio affect tire traction?", chunks, top_k=2)

    assert len(top) == 2
    assert top[0]["subject"] == "vehicle"


def test_build_user_prompt_with_context_includes_retrieved_chunks():
    example = {
        "id": 1,
        "type": "multiple_choice_single",
        "topic": "vehicle",
        "subtopic": "tire",
        "question": "How does slip ratio affect traction?",
        "options": {"A": "It always increases", "B": "It can peak then decrease"},
    }
    retrieved = [
        {"subject": "vehicle", "text": "Chunk 1: traction coefficient rises then falls after peak slip."},
        {"subject": "vehicle", "text": "Chunk 2: excessive slip leads to unstable sliding."},
    ]

    prompt = build_user_prompt_with_context(example, retrieved)

    assert "Retrieved Context:" in prompt
    assert "[vehicle] Chunk 1" in prompt
    assert "[vehicle] Chunk 2" in prompt
    assert "Final Answer:" in prompt
