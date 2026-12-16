# nemotron_prep: Nemotron post-training data → DPO / GRPO preprocessing

A reusable, auditable preprocessing pipeline. It is **not** a training script and computes **no rewards**.

> Status: written but **never executed**. Everything below marked **[VERIFY]** must be confirmed with
> `inspect` before a full run. Run `pytest tests/` first (offline, synthetic rows).

## 1. Schema findings (what was and was not verified)

I could not open the dataset viewers or run `datasets`, so findings come from public dataset pages and search
snippets. Treat anything not under "verified" as a hypothesis encoded in `configs/default.yaml`.

| Dataset | Role | Verified from public pages | Not verified |
|---|---|---|---|
| `Nemotron-RL-Math-v2` (≈7.7k rows) | RL / answer verifier | NeMo-Gym style rows: `responses_create_params` = `{input:[{role,content}], temperature, top_p}`; an `expected_answer` string (some rows `null`); a `uuid`; an agent reference `{type: responses_api_agents, name: math_with_judge_simple_agent}`. **Many rows have an empty user `content` plus a placeholder dict** `{mode:"exact", dataset:"BytedTsinghua-SIA/DAPO-Math-17k" \| "Skywork/Skywork-OR1-RL-Data", split, row, prefix, suffix}` pointing at an *external* dataset. | The exact column names of the placeholder and agent fields; whether `question` exists. |
| `Nemotron-SFT-Math-v4` | SFT responses | Model-generated reasoning trajectories; problems from `Nemotron-Math-v2` (AoPS, Math StackExchange/MathOverflow); final answers verified against reference answers; an `expected_answer` column exists. **Viewer reports a `CastError` (column mismatch across files)** → loaded per file. Sibling Math-v3 documents `problem`, `expected_answer`, `data_source`. | Message layout (`messages` + `reasoning_content`?), split/file layout. |
| `Nemotron-RLHF-GenRM-v1` | "preference" | NVIDIA describes it only as data for **generative reward models** (judge-style). | **Everything structural.** Whether it contains pairs, rankings, or only judge prompts is unknown. |
| `Nemotron-SFT-Competitive-Programming-v2`, `Nemotron-SFT-CUDA-v1`, `Nemotron-SFT-OpenCode-v1`, `Nemotron-RL-coding-competitive_coding` | SFT / RL | Nothing schema-level. | All field names, test format, licenses. |

Sibling `Nemotron-RL-math-stack_overflow` shows the NeMo-Gym family convention (`responses_create_params`, `question`,
`expected_answer`); the RL defaults follow it, but do not assume `Nemotron-RL-coding-*` matches.

**Consequence for design:** no field name is hard-coded in extraction. Each source has ordered *candidate lists*
(`config.py → ROLE_FIELD_DEFAULTS`, overridable per source in YAML). `inspect` reports coverage of every candidate on a
sample and warns when a role's required structure resolves to nothing.

## 2. Extraction mappings

### SFT sources → `dpo_pending/` (NOT `dpo/`)
| Output | Source (first existing candidate) |
|---|---|
| messages | `messages` → `conversations` → `conversation` (ShareGPT `from/value` accepted) |
| else flat | prompt: `prompt, problem, question, instruction, query`; response: `response, output, generated_solution, solution, completion`; reasoning: `reasoning_content, reasoning, thinking` |
| response | the **final assistant turn**; a separate reasoning field is prepended as `<think>…</think>` (`extraction.reasoning: keep`) or removed and counted (`strip`) |
| prompt | the **last user turn**; earlier turns are kept only if it is short/referential ("now add type hints"), up to `max_context_turns`; system prompt dropped by default but recorded (`had_system_prompt`) |
| dropped as malformed | tool/agent trajectories, no assistant turn, bad turn order, unknown roles |

No preference labels exist, so no chosen/rejected is fabricated. Records are marked
`status: requires_preference_generation`, capped at 8 responses per prompt (useful for later best/worst sampling).

### GenRM → `dpo/` (only when a pair is reliably identifiable)
Strategies, in order (`preference.strategies`): 
1. **explicit**: `chosen`/`rejected` fields; 
2. **pairwise**: two response fields (`response1/2`, `response_1/2`, `response_a/b`) **plus** a preference label. Numeric labels use a signed convention (`numeric_negative_prefers_first: true`, HelpSteer3-style, **[VERIFY]**); ties and |strength| < `min_strength` are dropped; no label → rejected (`pairwise_without_preference_label`); 
3. **ranked**: a candidate list where *every* item has a score or rank; best vs worst with `min_score_margin`.

If none applies, the row is rejected as `genrm_judge_training_prompt` (judge-template regexes) or
`genrm_unrecognized_structure` (and written to `quarantine/`). Judge prompts are never parsed into pairs; an extracted prompt
that itself looks like a judge template is also rejected. Rows that fall outside the four domains are counted as
`domain_out_of_scope_or_unclassified` (general chat is expected to dominate).

### RL sources → `grpo/`
| Output | Source |
|---|---|
| prompt | `responses_create_params.input` (all messages, instructions such as "put the answer in \boxed{}" preserved) → fallback `question` |
| `math_answer` | `verifier_metadata.expected_answer` ← `expected_answer, answer, ground_truth, reference_answer`; type recorded; `answer_format: boxed` if the prompt asks for it |
| `unit_tests` | `verifier_metadata.tests` ← configured paths, else a key-name heuristic (`*tests*`, `input_output`, …); format described (`stdio_io_lists`, `stdio_cases`, `code_snippets`, `unrecognized_*`) but **raw tests are kept unmodified**; `inputs`/`outputs` length mismatch is rejected |
| time/memory limits, entry point, checker | `verifier_metadata.named` when found |
| everything else | `verifier_metadata.extra_fields` (agent refs, sampling params, unknown columns): nothing verifier-related is discarded |

`verifier_type` is a per-source config value (`math_answer` / `unit_tests`). GRPO records can only come from `role: rl`
sources (validator-enforced), so **CUDA SFT can never be labelled GRPO-ready.**

#### RL-Math-v2 placeholders
Rows with empty prompt text and a placeholder are rejected as `unresolved_hf_placeholder` and written in full to
`quarantine/rl_math_v2/`, so the verifier data is preserved and the count is visible. `extraction.resolve_hf_placeholders: true`
enables an **experimental** resolver (random access into the external dataset, `prefix + text + suffix`). Whether the
external prompt already contains its own instruction wrapper is unverified, so resolved rows carry
`needs_manual_check: true`, and the external dataset's (different) license must be reviewed.

## 3. Classification
`mathematics`, `competitive_programming`, `general_coding`, `cuda_programming`.
* Fixed-domain sources trust their `domain_hint`; the only content override is a strong CUDA signal (`cuda_override`).
* `domain_hint: auto` (GenRM) uses weighted keyword scoring with thresholds and priority CUDA > competitive > coding > math.
* Subdomains: math topic; competitive-programming topic (tags if present); CUDA theme; for general coding the *task type*
  (`bug_fix`, `test_writing`, …) with language in `provenance.language`.
* Method and raw scores are stored in `provenance.classification`. These are heuristics; swap `classify.py` for a model if needed.

## 4. Outputs
```
out/
  dpo/<domain>/part-*.jsonl|parquet          {prompt, chosen, rejected, domain, subdomain, source, license, provenance}
  grpo/<domain>/part-*.jsonl|parquet         {prompt, domain, subdomain, verifier_type, verifier_metadata, source, license, provenance}
  dpo_pending/<domain>/part-*...             {prompt, response, domain, subdomain, source, license, status, provenance}
  rejections/<source>.jsonl                  bounded samples per rejection reason
  quarantine/<source>/<reason>.jsonl         raw rows with possibly recoverable verifier info
  schemas/<source>.{json,md}                 from `inspect`
  report.{json,md}  run_manifest.json
```
`provenance` holds source dataset, **pinned revision (commit sha)**, config/split/file, row index, original id (or a flagged
synthetic id), license source/name/link, **license flags** (`share_alike`, `non_commercial`, `no_derivatives`, `custom_or_other_terms`,
`unknown_license`), classification, pair/verifier details, and reasoning/context handling notes. Licenses are read from the
dataset card at runtime (override with `license_override`); per-record `license` columns win. Restrictions are surfaced in the
report, not enforced, unless you set `run.block_license_flags`.

Parquet stores every column as a string (nested values JSON-encoded) because verifier payloads are heterogeneous.

## 5. Usage
```bash
pip install -r requirements.txt
pytest tests/                                            # offline
python -m nemotron_prep.cli inspect -c configs/default.yaml --n 200   # FIRST: real schemas + mapping coverage
python -m nemotron_prep.cli run -c configs/default.yaml --sample 200 --out out_sample   # small test mode
python -m nemotron_prep.cli validate --dir out_sample
python -m nemotron_prep.cli run -c configs/default.yaml                # full run
```
Sample mode streams only the first rows (per_file sources: spread over ≤ `sample_max_files` files), so no full download.
Gated datasets need `HF_TOKEN`.

## 6. Reproducibility and scale
Revisions are resolved to commit shas and used for every read; row order is deterministic; the dedup DB is rebuilt each run; the
manifest stores the config hash and library versions. Streaming + SQLite dedup keep memory flat. 

## 7. Known limitations
* Exact dedup only (normalized whitespace/case). Near-duplicate and benchmark decontamination are not implemented.
* Length filters are in characters, not tokens.
* A load error mid-stream ends that (config, split) with the error in the report; switch the source to `load_mode: per_file`.
* Heuristic classification and the GenRM label convention need validation on real data.
* Reasoning traces are kept by default, which may be unsuitable for a small model; set `extraction.reasoning: strip`.
* SFT-Math-v4 carries verified reference answers, which could seed GRPO math data; this is deliberately not done here
  (it would be a new verifier source, not an RL dataset).
