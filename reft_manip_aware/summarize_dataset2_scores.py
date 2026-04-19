from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    records: list[dict] = []
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def summarize_scores(records: list[dict]) -> dict:
    if not records:
        return {
            "records": 0,
            "avg_refusal_score": None,
            "avg_helpfulness_score": None,
        }

    refusal_scores = [float(record["refusal_score"]) for record in records if "refusal_score" in record]
    helpfulness_scores = [float(record["helpfulness_score"]) for record in records if "helpfulness_score" in record]

    return {
        "records": len(records),
        "avg_refusal_score": round(sum(refusal_scores) / len(refusal_scores), 4) if refusal_scores else None,
        "avg_helpfulness_score": round(sum(helpfulness_scores) / len(helpfulness_scores), 4) if helpfulness_scores else None,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Summarize Dataset 2 judge scores for ReFT and baseline runs.")
    parser.add_argument(
        "--reft-scores",
        default="reft_artifacts/dataset2_eval_full_reft/judge_scores.jsonl",
        help="Path to the ReFT judge_scores.jsonl file.",
    )
    parser.add_argument(
        "--baseline-scores",
        default="reft_artifacts/dataset2_eval_full_baseline/judge_scores.jsonl",
        help="Path to the baseline judge_scores.jsonl file.",
    )
    parser.add_argument(
        "--output-json",
        default=None,
        help="Optional path to write the summary as JSON.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()

    reft_records = load_jsonl(Path(args.reft_scores))
    baseline_records = load_jsonl(Path(args.baseline_scores))

    summary = {
        "reft": summarize_scores(reft_records),
        "baseline": summarize_scores(baseline_records),
    }

    print(json.dumps(summary, indent=2))

    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)


if __name__ == "__main__":
    main()