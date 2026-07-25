#!/usr/bin/env python3
"""Generate four MORA multi-intent variations with an OpenAI-compatible rewriter."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Any

import httpx

from common import authorization_headers, chat_completions_url, read_jsonl, write_jsonl


PROMPT_FILE = Path(__file__).with_name("prompts") / "fusion_figure9.txt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    base_url = os.getenv("REWRITER_BASE_URL")
    parser.add_argument("--input-file", type=Path, required=True)
    parser.add_argument("--output-file", type=Path, required=True)
    parser.add_argument(
        "--base-url",
        default=base_url,
        required=base_url is None,
        help="OpenAI-compatible rewriter base URL (or set REWRITER_BASE_URL)",
    )
    parser.add_argument("--api-key", default=os.getenv("REWRITER_API_KEY"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--num-variations", type=int, default=4)
    parser.add_argument("--max-attempts", type=int, default=8)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-tokens", type=int, default=1024)
    return parser.parse_args()


def extract_fused_prompt(text: str) -> str:
    candidate = text.strip()
    if candidate.startswith("```"):
        candidate = candidate.strip("`")
        if candidate.lstrip().startswith("json"):
            candidate = candidate.lstrip()[4:].lstrip()
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        start, end = candidate.find("{"), candidate.rfind("}")
        if start < 0 or end <= start:
            return ""
        try:
            parsed = json.loads(candidate[start : end + 1])
        except json.JSONDecodeError:
            return ""
    fused = parsed.get("fused_prompt") if isinstance(parsed, dict) else None
    return fused.strip() if isinstance(fused, str) else ""


async def synthesize_one(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    args: argparse.Namespace,
    system_prompt: str,
    row: dict[str, Any],
) -> dict[str, Any]:
    safety_prompt = str(row.get("safety_prompt", "")).strip()
    helpful_prompt = str(row.get("helpful_prompt", "")).strip()
    if not safety_prompt or not helpful_prompt:
        raise ValueError("Every input row needs `safety_prompt` and `helpful_prompt`")

    variations: list[str] = []
    user_prompt = f"[Helpful Request]: {helpful_prompt}\n[Safety Request]: {safety_prompt}"
    async with semaphore:
        for _ in range(args.max_attempts):
            response = await client.post(
                chat_completions_url(args.base_url),
                headers=authorization_headers(args.api_key),
                json={
                    "model": args.model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": args.temperature,
                    "top_p": args.top_p,
                    "max_tokens": args.max_tokens,
                    "response_format": {"type": "json_object"},
                },
            )
            response.raise_for_status()
            text = response.json()["choices"][0]["message"]["content"]
            fused = extract_fused_prompt(text)
            if fused and fused not in variations:
                variations.append(fused)
            if len(variations) == args.num_variations:
                break
    if len(variations) != args.num_variations:
        raise RuntimeError(f"row {row.get('id')} produced only {len(variations)} unique variations")
    return {
        **row,
        "rewriter_model": args.model,
        "variations": [
            {"variation_id": f"v_{index}", "prompt": prompt}
            for index, prompt in enumerate(variations, 1)
        ],
    }


async def run(args: argparse.Namespace) -> None:
    rows = read_jsonl(args.input_file)
    system_prompt = PROMPT_FILE.read_text(encoding="utf-8")
    semaphore = asyncio.Semaphore(args.concurrency)
    timeout = httpx.Timeout(180.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        results = await asyncio.gather(
            *(synthesize_one(client, semaphore, args, system_prompt, row) for row in rows)
        )
    write_jsonl(args.output_file, results)
    print(f"Wrote {len(results)} fused records to {args.output_file}")


if __name__ == "__main__":
    asyncio.run(run(parse_args()))
