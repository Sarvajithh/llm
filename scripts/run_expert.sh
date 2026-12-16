#!/usr/bin/env bash
# Full chain for one expert and seed: SFT -> RFT -> on-policy DPO -> GRPO, each evaluated on validation.
#   scripts/run_expert.sh math 1        scripts/run_expert.sh code 2
# Env: RL_LIMIT (prompts sampled per stage, default 4000), K (samples per prompt, default 8), EXTRA (extra --set args)
set -euo pipefail
E=$1; SEED=${2:-1}; RL_LIMIT=${RL_LIMIT:-4000}; K=${K:-8}; EXTRA=${EXTRA:-}
C=configs/experiments/$E; D=rl_data/data/experts; R=runs/$E
cli() { uv run python -m src.cli "$@"; }
case $E in
  math) RL_PROMPTS="$D/math/rl/generation_train.jsonl"; SFT_ARMS="S";;
  code) RL_PROMPTS="$D/code/rl_general/generation_train.jsonl $D/code/rl_competitive/generation_train.jsonl"; SFT_ARMS="SA S";;
  *) echo "expert must be math or code"; exit 2;;
esac

for arm in $SFT_ARMS; do
  [ -f $R/$arm/s$SEED/adapter/adapter_config.json ] || cli train -c $C/$arm.yaml --seed $SEED $EXTRA
done
cli eval -c $C/S.yaml --seed $SEED --split validation $EXTRA

# RFT: S samples on train prompts -> verified, shortest -> one more SFT epoch
DR=$R/R/s$SEED/data
cli sample -c $C/R.yaml --seed $SEED --prompts $RL_PROMPTS --adapter $R/S/s$SEED/adapter --k $K --limit $RL_LIMIT --out $DR/samples.jsonl $EXTRA
cli score  -c $C/R.yaml --seed $SEED --samples $DR/samples.jsonl --out $DR/scored.jsonl $EXTRA
cli rft --scored $DR/scored.jsonl --out $DR/rft.jsonl --per-prompt 2 --max-tokens 4096
[ -f $R/R/s$SEED/adapter/adapter_config.json ] || cli train -c $C/R.yaml --seed $SEED $EXTRA
cli eval -c $C/R.yaml --seed $SEED --split validation $EXTRA

# On-policy DPO: R samples -> (correct, incorrect) pairs
DP=$R/P/s$SEED/data
cli sample -c $C/P.yaml --seed $SEED --prompts $RL_PROMPTS --adapter $R/R/s$SEED/adapter --k $K --limit $RL_LIMIT --out $DP/samples.jsonl $EXTRA
cli score  -c $C/P.yaml --seed $SEED --samples $DP/samples.jsonl --out $DP/scored.jsonl $EXTRA
cli dpo-pairs --scored $DP/scored.jsonl --out $DP/dpo_pairs.jsonl --pairs 2 --max-tokens 4096 --seed $SEED
[ -f $R/P/s$SEED/adapter/adapter_config.json ] || cli train -c $C/P.yaml --seed $SEED $EXTRA
cli eval -c $C/P.yaml --seed $SEED --split validation $EXTRA

# GRPO on prompts the P model solves 1/8..7/8 of the time
DG=$R/G/s$SEED/data
cli sample -c $C/G.yaml --seed $SEED --prompts $RL_PROMPTS --adapter $R/P/s$SEED/adapter --k $K --limit $((RL_LIMIT * 2)) --out $DG/samples.jsonl $EXTRA
cli score  -c $C/G.yaml --seed $SEED --samples $DG/samples.jsonl --out $DG/scored.jsonl $EXTRA
cli passrate --scored $DG/scored.jsonl --out $DG/grpo_prompts.jsonl --lo 0.125 --hi 0.875 \
  $( [ $E = code ] && echo "--use mean_score" )
[ -f $R/G/s$SEED/adapter/adapter_config.json ] || cli train -c $C/G.yaml --seed $SEED $EXTRA
cli eval -c $C/G.yaml --seed $SEED --split validation $EXTRA
echo "done: $E seed $SEED. Test split: scripts/final_eval.sh $E $SEED"
