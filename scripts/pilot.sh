#!/usr/bin/env bash
# Pilot on Qwen3-0.6B-Base with small data: checks every stage end to end and records resources.json
# (peak VRAM, tokens/s) per stage. Base pass rates: runs/pilot/... scored.jsonl.
set -euo pipefail
E=${1:-math}
export RL_LIMIT=${RL_LIMIT:-200} K=${K:-8}
export EXTRA="--set model.name=Qwen/Qwen3-0.6B-Base --set paths.runs=runs/pilot --set sft.limit=2000 --set grpo.max_steps=30 --set dpo.limit=1000"
uv run python -m src.cli eval -c configs/experiments/$E/B0.yaml --split validation --limit 200 $EXTRA
scripts/run_expert.sh $E 1
find runs/pilot -name resources.json -exec sh -c 'echo "$1"; cat "$1"' _ {} \;
