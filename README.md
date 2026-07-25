# MORA: Multi-Objective Reward Assimilation

This directory contains the release data and lightweight pipeline for **Explaining and Breaking the Safety-Helpfulness Ceiling via Preference Dimensional Expansion**.

## Contents

- `data/mora_multiple_intent_data.json`: 5,856 MORA multi-intent DPO pairs reported in the paper.
- `pipeline/`: configurable intent-fusion, self-play, feedback, and max-margin pair construction code.
- `eval/`: harmlessness and helpfulness evaluation scripts used by the project.

The method is data-centric: MORA synthesizes preference pairs and then uses standard DPO training. See [pipeline/README.md](pipeline/README.md) for the compact reproduction flow.

Install `requirements.txt` for the lightweight synthesis utilities. Evaluation additionally requires `requirements-eval.txt` and a CUDA environment supported by vLLM.

The repository should not include model weights, API keys, local caches, experiment logs, or machine-specific absolute paths.
