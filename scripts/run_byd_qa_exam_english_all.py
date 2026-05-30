import argparse
import json
import sys
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from rewrite_byd_qa_exam_english import rewrite_subject


ELECTROCHEM = "\u7535\u5316\u5b66\u4e0e\u7535\u6c60\u5efa\u6a21"
THERMO = "\u70ed\u529b\u5b66\u4e0e\u80fd\u91cf\u7cfb\u7edf"
VEHICLE = "\u8f66\u8f86\u52a8\u529b\u5b66\u4e0e\u80fd\u8017\u5efa\u6a21"

SUBJECTS = [ELECTROCHEM, THERMO, VEHICLE]

SUBJECT_TO_FILENAME = {
    ELECTROCHEM: "\u7535\u5316\u5b66\u4e0e\u7535\u6c60\u5efa\u6a21_cleaned.json",
    THERMO: "\u70ed\u529b\u5b66\u4e0e\u80fd\u91cf\u7cfb\u7edf_cleaned.json",
    VEHICLE: "\u8f66\u8f86\u52a8\u529b\u5b66\u4e0e\u80fd\u8017\u5efa\u6a21_cleaned.json",
}

SUBJECT_TO_OUTPUT_STEM = {
    ELECTROCHEM: "electrochem_exam_en",
    THERMO: "thermo_exam_en",
    VEHICLE: "vehicle_exam_en",
}


def save_json(path: str, data) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def run_all(
    model_path: str,
    input_dir: str,
    output_dir: str,
    terms_file: str,
    max_new_tokens: int,
    save_every: int,
    log_every: int,
) -> None:
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    subject_reports = []
    for subject in SUBJECTS:
        input_file = str(Path(input_dir) / SUBJECT_TO_FILENAME[subject])
        stem = SUBJECT_TO_OUTPUT_STEM[subject]
        output_file = str(output_root / f"{stem}.json")
        report_file = str(output_root / f"{stem}_report.json")

        print(f"Running subject pipeline for {subject}.", flush=True)
        rewrite_subject(
            model_path=model_path,
            input_file=input_file,
            output_file=output_file,
            report_file=report_file,
            terms_file=terms_file,
            subject=subject,
            max_new_tokens=max_new_tokens,
            save_every=save_every,
            log_every=log_every,
        )

        with open(report_file, encoding="utf-8") as f:
            subject_reports.append(json.load(f))

        save_json(
            str(output_root / "run_all_subjects_summary.json"),
            {
                "model_path": model_path,
                "input_dir": input_dir,
                "output_dir": output_dir,
                "terms_file": terms_file,
                "subjects": subject_reports,
                "completed_subjects": len(subject_reports),
                "total_subjects": len(SUBJECTS),
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--terms-file", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=25)
    args = parser.parse_args()

    run_all(
        model_path=args.model_path,
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        terms_file=args.terms_file,
        max_new_tokens=args.max_new_tokens,
        save_every=args.save_every,
        log_every=args.log_every,
    )


if __name__ == "__main__":
    main()
