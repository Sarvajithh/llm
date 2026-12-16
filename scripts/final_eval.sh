#!/usr/bin/env bash
# Test-split evaluation of every arm of one expert and seed (run once, after choosing checkpoints on validation),
# plus lm-eval and paired comparisons of consecutive arms.
set -euo pipefail
E=$1; SEED=${2:-1}; C=configs/experiments/$E; R=runs/$E
cli() { uv run python -m src.cli "$@"; }
ARMS="B0 N1 S R P G Q"; [ $E = code ] && ARMS="B0 N1 SA S R P G Q"
for arm in $ARMS; do
  cli eval -c $C/$arm.yaml --seed $SEED --split test
  cli lm-eval -c $C/$arm.yaml --seed $SEED
done
prev=B0
for arm in S R P G; do
  echo "== $arm vs $prev"; cli compare --a $R/$prev/s$SEED/eval_test/scored.jsonl --b $R/$arm/s$SEED/eval_test/scored.jsonl
  prev=$arm
done
echo "== S vs N1 (data quality)"; cli compare --a $R/N1/s$SEED/eval_test/scored.jsonl --b $R/S/s$SEED/eval_test/scored.jsonl
