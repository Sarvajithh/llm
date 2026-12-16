# Qwen3-1.7B Math and Code experts on one 8 GB GPU

Post-training study: does careful post-training (clean, verified, length-matched data; SFT → RFT → on-policy
DPO → GRPO) measurably improve a small base model, beyond the same budget of naively prepared data?
Plan, arms and protocol: [rl_data/POST_TRAINING_PLAN.md](rl_data/POST_TRAINING_PLAN.md).

```text
rl_data/                 data: Nemotron + KodCode/OpenCodeInstruct/DeepCoder -> cleaned, split, decontaminated,
                         token-filtered, sampled expert datasets (own README and tests)
src/config               YAML configs with `extends:`, --set overrides, {seed}/{runs}/{data} placeholders
src/data                 build outputs -> pre-rendered Qwen3 prompt/completion text (same bytes everywhere)
src/training             backend (Unsloth | TRL+PEFT, 4-bit, LoRA | PiSSA), SFT, DPO (+NLL), GRPO (vLLM)
src/generation           vLLM sampling (FP8 KV cache, LoRA), scoring, pass-rate filter, RFT sets, DPO pairs
src/rewards              math-verify; Docker sandbox with partial credit (stdio, function calls, asserts, pytest)
src/evaluation           avg@k / pass@k with bootstrap CIs, paired bootstrap, lm-eval-harness wrapper
src/export               merge adapter, GGUF via llama.cpp
configs/base.yaml        shared model / LoRA / sampling / sandbox settings
configs/experiments/     <expert>/<arm>.yaml: B0 base, N1 naive SFT, (SA) S SFT, R RFT, P DPO, G GRPO, Q official Qwen3
scripts/                 build_data.sh, pilot.sh, run_expert.sh, final_eval.sh
docker/                  sandbox image
```

Each expert is ONE LoRA adapter on the shared base: every stage continues the previous stage's adapter
(`init_adapter`); DPO's reference policy is the same adapter loaded frozen. Runs write to
`runs/<expert>/<arm>/s<seed>/` (`adapter/`, `config.resolved.yaml`, `resources.json`, `eval_<split>/metrics.json`).

## Setup (WSL2 Ubuntu, CUDA)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv lock                                   # once; commit uv.lock
uv sync --extra train --extra unsloth --extra eval --extra dev
docker build -t llm-sandbox:py311 -f docker/sandbox.Dockerfile docker/
wandb login                               # or --set tracking.report_to=none
huggingface-cli login                     # gated datasets, higher rate limits
```

If Unsloth and the pinned TRL/vLLM disagree, use the plain backend: `uv sync --extra train --extra eval`
and `--set backend=trl`.

## Run

```bash
scripts/build_data.sh                     # rl_data run + build (+ naive variant); read build_report.md
scripts/pilot.sh math                     # Qwen3-0.6B-Base, small data: every stage + resources.json
scripts/run_expert.sh math 1              # S -> R -> P -> G for seed 1 (repeat for seeds 2, 3)
scripts/run_expert.sh code 1              # SA -> S -> R -> P -> G
uv run python -m src.cli train -c configs/experiments/math/N1.yaml --seed 1     # naive-data ablation
scripts/final_eval.sh math 1              # test split, lm-eval, paired comparisons
```

Single steps:

```bash
uv run python -m src.cli train   -c configs/experiments/math/S.yaml --seed 1 --set sft.learning_rate=2e-4
uv run python -m src.cli sample  -c configs/experiments/math/R.yaml --prompts rl_data/data/experts/math/rl/generation_train.jsonl \
    --adapter runs/math/S/s1/adapter --k 8 --limit 2000 --out /tmp/s.jsonl
uv run python -m src.cli score   -c configs/experiments/math/R.yaml --samples /tmp/s.jsonl --out /tmp/scored.jsonl
uv run python -m src.cli eval    -c configs/experiments/math/G.yaml --seed 1 --split validation
uv run python -m src.cli compare --a runs/math/P/s1/eval_test/scored.jsonl --b runs/math/G/s1/eval_test/scored.jsonl
uv run python -m src.cli lm-eval -c configs/experiments/math/S.yaml --seed 1 --dry-run
```

PiSSA arm: `--set backend=trl --set lora.init=pissa` after
`uv run python -m src.cli prepare-pissa -c configs/experiments/math/S.yaml --out runs/pissa/1`; the saved adapter is
converted to a plain LoRA (rank 2r) on the original base, so vLLM and lm-eval serve it unchanged.

## Memory notes (8 GB)

- Training: 4-bit base, LoRA r=64, gradient checkpointing (Unsloth), paged 8-bit AdamW, batch 1 × accumulation 16 at 8K.
- GRPO: vLLM shares the GPU (`grpo.vllm_gpu_memory_utilization: 0.35`), group 6, completions ≤ 3K tokens.
  If it does not fit, lower `num_generations` to 4 and `max_completion_length` to 2048.
- Sampling/eval: vLLM with `kv_cache_dtype: fp8`, `max_num_seqs: 64`.
- Every training run writes `resources.json` (peak VRAM, tokens/s) for the pilot table.

## Safety

Model-written code runs only in the Docker sandbox (no network, read-only root, non-root user, memory/CPU/PID
limits). lm-eval's HumanEval/MBPP execute code on the host (`--confirm_run_unsafe_code`): run those inside a
container or VM. KodCode-V1 is CC-BY-NC-4.0: adapters trained on it are for research use.

## Tests

```bash
uv run pytest                              # src/ (no GPU needed)
cd rl_data && uv run pytest                # data pipeline
```
