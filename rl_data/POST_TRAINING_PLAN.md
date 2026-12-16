# Post-training plan: Qwen3-1.7B Math and Code experts on one RTX 4070 (8 GB)

**Claim to establish:** careful post-training (clean, verified, length-matched data; SFT → RFT/DPO → GRPO)
improves a small base model measurably and repeatably, beyond what the same budget of naively prepared data gives.

| | |
|---|---|
| Base model | `Qwen/Qwen3-1.7B-Base` (pilot: `Qwen/Qwen3-0.6B-Base`) |
| Experts | **Math** and **Code**, each one LoRA adapter on the shared base |
| Machine | RTX 4070 8 GB, WSL2 Ubuntu |
| Training | Unsloth + TRL (fallback: plain TRL + PEFT, QPiSSA init if Unsloth lacks PiSSA) |
| Generation | vLLM with FP8 KV cache (offline RFT/DPO sampling, GRPO rollouts, evaluation) |
| Rewards | math-verify (math); Docker sandbox, partial credit = fraction of tests passed (code) |
| Evaluation | lm-eval-harness + own avg@k held-out eval (same verifiers as training) |
| Tracking | W&B; `uv.lock` for exact dependency versions |

Legend: ✅ done · 🔧 implemented, needs a full run · 🧪 to build/run

---

## 1. Experimental design

Arms, per expert:

| Arm | What |
|---|---|
| B0 | base model, few-shot (lm-eval) and zero-shot chat template |
| S | + SFT (distillation) |
| P | S + RFT, then on-policy DPO |
| G | P + GRPO |
| N1 | **naive** SFT: same token budget, no filters/dedup/selection, truncated instead of dropped |
| Q | official `Qwen/Qwen3-1.7B` (reference ceiling, not a target) |

- 2–3 seeds per trained arm; report avg@k with 95% CIs, paired bootstrap between consecutive arms.
- Checkpoints are chosen on **validation**; **test** is read once per arm at the end.
- Each arm has one config file per seed (`configs/experiments/<expert>/<arm>_s<seed>.yaml`).

## 2. Sources (configs/default.yaml) ✅

| Expert | Stage | Source | Notes |
|---|---|---|---|
| Math | SFT | nvidia/Nemotron-SFT-Math-v4 | verified traces; shortest per problem under 8K tokens |
| Math | RL | nvidia/Nemotron-RL-Math-v2 | DAPO/Skywork placeholder rows resolved; answers verified by math-verify |
| Code A | SFT | nvidia/OpenCodeInstruct | only `average_test_score == 1.0`; non-thinking |
| Code A | SFT | KodCode/KodCode-V1 (`train` only) | **CC-BY-NC-4.0: research only**; raw solutions fenced as python |
| Code A | SFT | CP-v2 `exercism.jsonl` | Aider edit format, system prompt kept |
| Code A | SFT | CP-v2 `text_to_sql.jsonl` | disabled; optional extra |
| Code B | SFT | nvidia/Nemotron-SFT-Competitive-Programming-v2 | thinking; traces are 160K–390K chars, so few fit 8K tokens |
| Code | RL | KodCode-V1 | pytest module per problem (`from solution import …`) |
| Code | RL | nvidia/Nemotron-RL-coding-competitive_coding | stdin/stdout tests |
| Code | RL | agentica-org/DeepCoder-Preview-Dataset `taco` + `primeintellect` | ≥5 tests each; `lcbv5`/`codeforces` excluded (eval overlap) |
| — | — | SFT-OpenCode-v1, RLHF-GenRM-v1, RL-Agentic-SWE-Pivot-v1 | kept in config, **disabled** (agentic / judge prompts / 10–40K-token prompts) |

BAAI/TACO is not added: DeepCoder's `taco` config is its verified subset. CUDA-v1 is not configured (kernels only inside tool calls).

## 3. From extracted records to expert datasets (`build`, configs/experts.yaml) 🔧

```
run   -c configs/default.yaml                         -> out/          (clean records per stage)
run   -c configs/default.yaml --naive --out out_naive -> out_naive/    (N1 input)
build -c configs/experts.yaml [--naive]               -> data/experts[/_naive]/<expert>/<pool>/
```

Per pool, in order:

1. **Token lengths** with the Qwen3 tokenizer and chat template (`enable_thinking` per pool). Limits:
   SFT thinking ≤ 8K (prompt+response), SFT non-thinking ≤ 2K, RL prompts ≤ 1K (DPO pairs ≤ 4K at generation time).
   The report gives survival at 1K/2K/4K/8K: this decides the final limits after the pilot.
2. **Shortest correct per problem** for SFT (all sources' responses are already verified); one prompt per problem for RL.
3. **Held-out split by problem hash**: 3% test + 2% validation. The problem key strips instruction boilerplate, so
   the same problem gets the same split in every source and pool.
4. **Decontamination** of train: any 13-gram shared with GSM8K, MATH-500, AIME 2024/2025, HumanEval+, MBPP+,
   LiveCodeBench, or with any held-out problem of any pool → dropped (counts in `build_report.md`).
5. **Stratified, nested, seeded sampling**: strata (subdomain / source / difficulty) interleaved by weighted
   round-robin, no stratum above 35%; budgets take a prefix, so smaller budgets are subsets of larger ones
   (`build.sample_rank`). Token budgets for SFT, item budgets elsewhere.
6. **Generation export** for RL pools: `generation_{train,validation,test}.jsonl` = `{id, messages, prompt, verifier}`.

Starting budgets (fix after the pilot): Math SFT 80M tokens; Code SFT A 30M tokens, B 30M tokens.

## 4. Pilot (Qwen3-0.6B-Base, then 1.7B) 🧪

Measure before committing GPU-days:

- token survival at 2K/4K/8K per pool (from `build_report.md`);
- base pass rate on RL prompts, 8 samples each → keep prompts with pass rate in [1/8, 7/8] for GRPO;
- training tokens/s and peak VRAM for SFT at 2K/8K, DPO at 4K, GRPO group 4–6 × 2–4K;
- whether PiSSA init works under Unsloth (else QLoRA, or plain TRL+PEFT with QPiSSA).

## 5. Post-training per expert 🧪

**Math**
1. SFT on the math pool (thinking), LoRA r=64, lr 1e-4–2e-4, 1–2 epochs, packing, Liger/Unsloth CE.
2. RFT: sample k=8 per train RL prompt with vLLM, keep verified-correct, shortest first; one SFT epoch on those.
3. On-policy DPO: correct vs incorrect samples of the same prompt, β≈0.1 + NLL (RPO), ≤4K tokens.
4. GRPO on prompts with base pass rate 1/8–7/8: group 4–6, completions 2–4K, DAPO clip-higher, token-level loss,
   no std normalisation (Dr.GRPO), overlong penalty, dynamic sampling.

**Code**
1. SFT phase A (general, mostly non-thinking), then phase B (competitive, thinking).
2. RFT / DPO with test execution in the sandbox.
3. GRPO with partial credit (fraction of tests passed), curriculum easy → medium by base pass rate.

## 6. Evaluation 🧪

- lm-eval-harness: GSM8K, MATH-500/minerva, AIME 24/25 (avg@k), HumanEval+, MBPP+, LiveCodeBench (date-filtered).
- Own held-out eval on `generation_test.jsonl` with the training verifiers, avg@k (k=4–8), temperature 0.6.
- Same prompts, decoding and seeds for every arm; regressions on the other expert's benchmarks are reported too.

## 7. Order of work

1. ✅ Pipeline: sources, placeholders, network resilience, per-source options.
2. 🔧 `build`: token filter, split, decontamination, sampler, naive variant, generation export.
3. 🔧 `src/` refactor (written, unit-tested without GPU): Qwen3 configs, Unsloth/TRL backend, offline RFT/DPO generation, vLLM GRPO, sandbox, eval, one config per arm and seed.
4. 🧪 Pilot on 0.6B → 5. Math expert on 1.7B → 6. Code expert on 1.7B → 7. Write-up.

## 8. Risks

| Risk | Mitigation |
|---|---|
| 8 GB VRAM | 4-bit base, LoRA, Unsloth gradient checkpointing, FP8 KV cache in vLLM, short GRPO groups |
| GRPO on one GPU swaps vLLM and trainer | vLLM colocate/sleep mode, or offline rollouts between steps |
| Few CP traces fit 8K | Code B budget is small; competitive skill comes mainly from RL |
| KodCode is non-commercial | research use only; `block_license_flags: [non_commercial]` removes it |
| Short problems (< 13 words) escape n-gram decontamination | exact-key match catches identical ones; listed as a limitation |
| Benchmark leakage via paraphrase | 13-gram + cross-pool held-out check; report contamination counts |
