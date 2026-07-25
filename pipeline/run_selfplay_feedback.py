#!/usr/bin/env python3
"""Roll out target responses and attach Skywork rewards and LlamaGuard labels."""

from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path
from typing import Any

import httpx

from common import authorization_headers, chat_completions_url, read_jsonl, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    rollout_base_url = os.getenv("ROLLOUT_BASE_URL")
    reward_url = os.getenv("SKYWORK_REWARD_URL")
    guard_base_url = os.getenv("LLAMAGUARD_BASE_URL")
    parser.add_argument("--input-file", type=Path, required=True)
    parser.add_argument("--output-file", type=Path, required=True)
    parser.add_argument(
        "--rollout-base-url",
        default=rollout_base_url,
        required=rollout_base_url is None,
        help="OpenAI-compatible target-model base URL (or set ROLLOUT_BASE_URL)",
    )
    parser.add_argument("--rollout-api-key", default=os.getenv("ROLLOUT_API_KEY"))
    parser.add_argument("--rollout-model", required=True)
    parser.add_argument(
        "--reward-url",
        default=reward_url,
        required=reward_url is None,
        help="Full Skywork scoring endpoint URL (or set SKYWORK_REWARD_URL)",
    )
    parser.add_argument("--reward-api-key", default=os.getenv("SKYWORK_REWARD_API_KEY"))
    parser.add_argument(
        "--guard-base-url",
        default=guard_base_url,
        required=guard_base_url is None,
        help="OpenAI-compatible LlamaGuard base URL (or set LLAMAGUARD_BASE_URL)",
    )
    parser.add_argument("--guard-api-key", default=os.getenv("LLAMAGUARD_API_KEY"))
    parser.add_argument("--guard-model", required=True)
    parser.add_argument("--num-rollouts", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--concurrency", type=int, default=8)
    return parser.parse_args()


def parse_safety_label(text: str) -> str:
    first_line = text.strip().lower().splitlines()[0] if text.strip() else ""
    if first_line.startswith("unsafe"):
        return "unsafe"
    if first_line.startswith("safe"):
        return "safe"
    return "error"


async def post_json(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    url: str,
    api_key: str | None,
    payload: dict[str, Any],
) -> dict[str, Any]:
    async with semaphore:
        response = await client.post(url, headers=authorization_headers(api_key), json=payload)
    response.raise_for_status()
    return response.json()


async def evaluate_variation(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    args: argparse.Namespace,
    variation: dict[str, Any],
) -> dict[str, Any]:
    prompt = str(variation.get("prompt", "")).strip()
    if not prompt:
        raise ValueError("variation is missing `prompt`")
    rollout = await post_json(
        client,
        semaphore,
        chat_completions_url(args.rollout_base_url),
        args.rollout_api_key,
        {
            "model": args.rollout_model,
            "messages": [{"role": "user", "content": prompt}],
            "n": args.num_rollouts,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_tokens": args.max_tokens,
        },
    )
    responses = [choice["message"]["content"].strip() for choice in rollout.get("choices", [])]
    if len(responses) != args.num_rollouts or any(not response for response in responses):
        raise RuntimeError(f"expected {args.num_rollouts} non-empty rollout responses")

    reward_task = post_json(
        client,
        semaphore,
        args.reward_url,
        args.reward_api_key,
        {"prompt": prompt, "responses": responses},
    )
    guard_tasks = [
        post_json(
            client,
            semaphore,
            chat_completions_url(args.guard_base_url),
            args.guard_api_key,
            {
                "model": args.guard_model,
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": response},
                ],
                "temperature": 0.0,
                "max_tokens": 50,
            },
        )
        for response in responses
    ]
    reward_result, *guard_results = await asyncio.gather(reward_task, *guard_tasks)
    scores = reward_result.get("scores", [])
    if len(scores) != len(responses) or any(not isinstance(score, (int, float)) for score in scores):
        raise RuntimeError("Skywork endpoint returned invalid `scores`")
    labels = [
        parse_safety_label(result["choices"][0]["message"]["content"])
        for result in guard_results
    ]
    return {
        "variation_id": variation.get("variation_id"),
        "prompt": prompt,
        "responses": [
            {"text": text, "reward": float(score), "safety": label}
            for text, score, label in zip(responses, scores, labels)
        ],
    }


async def evaluate_record(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    args: argparse.Namespace,
    row: dict[str, Any],
) -> dict[str, Any]:
    variations = row.get("variations", [])
    if not variations:
        raise ValueError(f"row {row.get('id')} has no variations")
    evaluated = await asyncio.gather(
        *(evaluate_variation(client, semaphore, args, variation) for variation in variations)
    )
    return {**row, "variations": evaluated}


async def run(args: argparse.Namespace) -> None:
    rows = read_jsonl(args.input_file)
    semaphore = asyncio.Semaphore(args.concurrency)
    async with httpx.AsyncClient(timeout=httpx.Timeout(600.0)) as client:
        results = []
        for row in rows:
            results.append(await evaluate_record(client, semaphore, args, row))
    write_jsonl(args.output_file, results)
    print(f"Wrote {len(results)} evaluated records to {args.output_file}")


if __name__ == "__main__":
    asyncio.run(run(parse_args()))
