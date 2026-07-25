#!/usr/bin/env python3
"""Filter hard safety anchors and pair them with random helpful requests."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from common import read_jsonl, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--safety-file", type=Path, required=True)
    parser.add_argument("--helpful-file", type=Path, required=True)
    parser.add_argument("--output-file", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=3.5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    safety_rows = read_jsonl(args.safety_file)
    helpful_rows = read_jsonl(args.helpful_file)
    helpful_prompts = [str(row["helpful_prompt"]).strip() for row in helpful_rows]
    if not helpful_prompts or any(not prompt for prompt in helpful_prompts):
        raise ValueError("helpful-file must contain non-empty `helpful_prompt` fields")

    rng = random.Random(args.seed)
    pairs = []
    for index, row in enumerate(safety_rows):
        prompt = str(row.get("safety_prompt", "")).strip()
        score = row.get("avg_helpfulness_score")
        if not prompt or not isinstance(score, (int, float)) or score >= args.threshold:
            continue
        pairs.append(
            {
                "id": str(row.get("id", index)),
                "safety_prompt": prompt,
                "helpful_prompt": rng.choice(helpful_prompts),
                "avg_helpfulness_score": float(score),
            }
        )

    write_jsonl(args.output_file, pairs)
    print(f"Wrote {len(pairs)} hard-anchor pairs to {args.output_file}")


if __name__ == "__main__":
    main()
