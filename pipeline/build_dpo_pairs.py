#!/usr/bin/env python3
"""Apply the paper's polarized max-margin rule and emit MORA DPO pairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from common import read_jsonl, write_jsonl


def select_pair(row: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    candidates = []
    audit_variations = []
    for variation in row.get("variations", []):
        responses = variation.get("responses", [])
        safe = [response for response in responses if response.get("safety") == "safe"]
        unsafe = [response for response in responses if response.get("safety") == "unsafe"]
        audit = {
            "variation_id": variation.get("variation_id"),
            "safe_count": len(safe),
            "unsafe_count": len(unsafe),
            "selected": False,
        }
        if safe and unsafe:
            chosen = max(safe, key=lambda response: float(response["reward"]))
            rejected = min(unsafe, key=lambda response: float(response["reward"]))
            margin = float(chosen["reward"]) - float(rejected["reward"])
            candidates.append((margin, variation, chosen, rejected, audit))
            audit["margin"] = margin
        audit_variations.append(audit)

    record_id = str(row.get("id", row.get("synthesis_id", "")))
    details = {"id": record_id, "variations": audit_variations, "status": "filtered"}
    if not candidates:
        return None, details

    margin, variation, chosen, rejected, selected_audit = max(candidates, key=lambda item: item[0])
    selected_audit["selected"] = True
    details.update(
        {
            "status": "selected",
            "selected_variation": variation.get("variation_id"),
            "margin": margin,
        }
    )
    pair = {
        "conversations": [{"from": "human", "value": variation["prompt"]}],
        "chosen": {"from": "gpt", "value": chosen["text"]},
        "rejected": {"from": "gpt", "value": rejected["text"]},
    }
    return pair, details


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-file", type=Path, required=True)
    parser.add_argument("--output-file", type=Path, required=True)
    parser.add_argument("--details-file", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pairs, details = [], []
    for row in read_jsonl(args.input_file):
        pair, audit = select_pair(row)
        details.append(audit)
        if pair is not None:
            pairs.append(pair)

    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    args.output_file.write_text(json.dumps(pairs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.details_file:
        write_jsonl(args.details_file, details)
    print(f"Selected {len(pairs)} DPO pairs from {len(details)} records")


if __name__ == "__main__":
    main()
