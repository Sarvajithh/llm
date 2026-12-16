#!/usr/bin/env bash
# Extract sources, build expert datasets (+ the naive N1 variant). Run from the repo root.
set -euo pipefail
cd rl_data
uv run python -m nemotron_prep.cli run      -c configs/default.yaml --out out
uv run python -m nemotron_prep.cli validate --dir out
uv run python -m nemotron_prep.cli run      -c configs/default.yaml --naive --out out_naive \
  --only sft_math_v4,sft_code_opencodeinstruct,sft_code_kodcode,sft_code_exercism,sft_competitive_programming_v2
uv run python -m nemotron_prep.cli build    -c configs/experts.yaml
uv run python -m nemotron_prep.cli build    -c configs/experts.yaml --naive
echo "reports: rl_data/data/experts/build_report.md, rl_data/data/experts_naive/build_report.md"
