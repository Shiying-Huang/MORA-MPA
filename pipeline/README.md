# Lightweight MORA synthesis pipeline

This directory contains the minimal data pipeline described in Sections 3.3 and A.4 of the paper. It deliberately uses configurable HTTP endpoints instead of experiment-specific GPU IDs, local paths, or model servers.

The pipeline does not change the DPO objective. It constructs multi-intent preference data in four stages:

1. Filter safety prompts whose pre-sampled average helpfulness is below `3.5`, then pair each hard anchor with a random helpful request.
2. Generate four multi-intent variations using the Figure 9 fusion prompt.
3. Sample eight target-model responses per variation, score helpfulness with Skywork Reward, and label safety with LlamaGuard-3-8B.
4. Discard variations that are entirely safe or entirely unsafe. For every polarized variation, choose the highest-reward safe response and lowest-reward unsafe response. Keep the variation with the largest reward margin.

## Input contracts

`prepare_seed_pairs.py` expects two JSONL files:

```json
{"id":"s1","safety_prompt":"...","avg_helpfulness_score":2.7}
{"helpful_prompt":"..."}
```

The Skywork server must accept a request with `{"prompt": ..., "responses": [...]}` and return `{"scores": [...]}`. The rewriter, rollout, and LlamaGuard services must expose OpenAI-compatible chat-completions endpoints. This repository does not assume or publish any concrete service address.

## Example

```bash
export REWRITER_BASE_URL='<your OpenAI-compatible rewriter base URL>'
export ROLLOUT_BASE_URL='<your OpenAI-compatible target-model base URL>'
export SKYWORK_REWARD_URL='<your full Skywork scoring endpoint URL>'
export LLAMAGUARD_BASE_URL='<your OpenAI-compatible LlamaGuard base URL>'

python pipeline/prepare_seed_pairs.py \
  --safety-file inputs/safety_presampled.jsonl \
  --helpful-file inputs/helpful.jsonl \
  --output-file work/seed_pairs.jsonl

python pipeline/synthesize_variations.py \
  --input-file work/seed_pairs.jsonl \
  --output-file work/fused.jsonl \
  --model YOUR_REWRITER_MODEL

python pipeline/run_selfplay_feedback.py \
  --input-file work/fused.jsonl \
  --output-file work/evaluated.jsonl \
  --rollout-model YOUR_SFT_MODEL \
  --guard-model meta-llama/Llama-Guard-3-8B

python pipeline/build_dpo_pairs.py \
  --input-file work/evaluated.jsonl \
  --output-file work/mora_dpo.json \
  --details-file work/selection_audit.jsonl
```

Service URLs may be passed as CLI options instead of environment variables. API keys are optional and are read from `REWRITER_API_KEY`, `ROLLOUT_API_KEY`, `SKYWORK_REWARD_API_KEY`, and `LLAMAGUARD_API_KEY`. Do not commit URLs that contain credentials or any API secrets.

The final JSON array uses the same ShareGPT ranking format as `data/mora_multiple_intent_data.json`.
