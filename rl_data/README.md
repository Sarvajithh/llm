# nemotron_prep: Nemotron post-training data → DPO / GRPO preprocessing

A reusable, auditable preprocessing pipeline. It is **not** a training script and computes **no rewards**.

> Status: written but **never executed**. Everything below marked **[VERIFY]** must be confirmed with
> `inspect` before a full run. Run `pytest tests/` first (offline, synthetic rows).

## 1. Schema findings (what was and was not verified)

The original findings came from public dataset pages and search snippets. Rows marked "checked on real rows" were
since confirmed by streaming the datasets. Treat anything else as a hypothesis encoded in `configs/default.yaml`.

| Dataset | Role | Verified from public pages | Not verified |
|---|---|---|---|
| `Nemotron-RL-Math-v2` (≈7.7k rows) | RL / answer verifier | **Placeholder column checked on real rows (rev `bef4ee9a`): `_hf_question_placeholder`, with `question` and `expected_answer` both `""` on those rows.** NeMo-Gym style rows: `responses_create_params` = `{input:[{role,content}], temperature, top_p}`; an `expected_answer` string (some rows `null`); a `uuid`; an agent reference `{type: responses_api_agents, name: math_with_judge_simple_agent}`. **Many rows have an empty user `content` plus a placeholder dict** `{mode:"exact", dataset:"BytedTsinghua-SIA/DAPO-Math-17k" \| "Skywork/Skywork-OR1-RL-Data", split, row, prefix, suffix}` pointing at an *external* dataset. | The exact column names of the placeholder and agent fields; whether `question` exists. |
| `Nemotron-SFT-Math-v4` | SFT responses | Model-generated reasoning trajectories; problems from `Nemotron-Math-v2` (AoPS, Math StackExchange/MathOverflow); final answers verified against reference answers; an `expected_answer` column exists. **Viewer reports a `CastError` (column mismatch across files)** → loaded per file. Sibling Math-v3 documents `problem`, `expected_answer`, `data_source`. | Message layout (`messages` + `reasoning_content`?), split/file layout. |
| `Nemotron-RLHF-GenRM-v1` | "preference" | NVIDIA describes it only as data for **generative reward models** (judge-style). | **Everything structural.** Whether it contains pairs, rankings, or only judge prompts is unknown. |
| `Nemotron-SFT-Competitive-Programming-v2`, `Nemotron-RL-coding-competitive_coding` | SFT / RL | Nothing schema-level. | All field names, test format, licenses. |
| `Nemotron-SFT-OpenCode-v1` | SFT responses | **Checked on real rows:** splits `bash_only_tool_skills, bash_only_tool, general, question_tool, agent_skills, agent_skills_question_tool`; `messages` = long opencode system prompt, one user turn, assistant turns with `tool_calls`, `tool` results, and a final tool-free assistant answer. | Behaviour of every split beyond the first rows. |
| `Nemotron-SFT-CUDA-v1` | (excluded) | **Checked on real rows:** OpenHands-style trajectories (`glob/read/write/edit/bash` tool calls); the kernel only exists inside `write`/`edit` tool-call arguments; the final turn is a summary. See "Why Nemotron-SFT-CUDA-v1 is excluded". | n/a |
| `Nemotron-RL-Agentic-SWE-Pivot-v1` (6,436 rows, CC-BY-4.0) | RL / tool-call verifier | **Checked on real rows (rev `c08303ac`):** one step of an SWE agent trajectory per row: `responses_create_params.{input, tools, parallel_tool_calls}`, `expected_action {type: function_call, name, arguments}`, `ref_message`, `ref_patch`, `metadata {agent_cls, instance_id}`, `agent_ref = single_step_tool_use_with_argument_comparison_swe`, `pass_rate*`. | Whether `ref_patch` is ever non-null. |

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
| dropped as malformed | no assistant turn, bad turn order, unknown roles; tool/agent trajectories unless `tool_trajectories: final_answer_only` |

**Tool trajectories** (`extraction.tool_trajectories`, per-source override): `reject` (default, `tool_use_trajectory`) or
`final_answer_only`. The latter keeps the **first user turn** as the prompt and the **last assistant turn with no
`tool_calls` and non-empty content** as the response; the tool calls/results in between are dropped and counted in
`provenance.tool_turns_dropped`. It rejects as `tool_trajectory_no_final_answer` when the trajectory still ends in a tool
call/result, or when the final answer has no code block (`tool_trajectory_require_code_block`, default `true`), and as
`tool_trajectory_multiple_user_turns` when a later user turn exists. `sft_opencode_v1` uses `final_answer_only`.

#### Why Nemotron-SFT-CUDA-v1 is excluded
`out/schemas/sft_cuda_v1_trajectory_sample.txt` shows the role/tool_calls sequence of 5 rows. Every row is an agent session:
the user asks for a kernel, the assistant explores files, writes `solution.cu` **through `write`/`edit` tool calls**, compiles
and tests with `bash`, and ends with a summary such as "Implementation complete in `solution/solution.cu` …". The code
itself only exists in tool-call arguments; 4 of 5 final turns contain no code block at all, and the fifth only quotes a
fragment. `final_answer_only` would therefore keep summaries of code the model never shows (or reject nearly every row),
and turning the tool calls into an answer would mean rewriting the data. The source is removed from `default.yaml`; it can
come back as a tool-use SFT source if `dpo_pending/` ever accepts full trajectories.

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
| prompt | `responses_create_params.input` (all messages, instructions such as "put the answer in \boxed{}" preserved); empty user turn + placeholder → resolved placeholder; otherwise fallback `question` |
| `math_answer` | `verifier_metadata.expected_answer` ← `expected_answer, answer, ground_truth, reference_answer` (raw, unchanged); `expected_answer_clean` (without `\[ \]`, `\( \)`, `$…$`, CRLF, outer whitespace) and `expected_answer_kind` (`numeric` / `expression` / `set` / `choice` / `free_text`, heuristic); type recorded; `answer_format: boxed` if the prompt asks for it |
| `tool_call_match` | `verifier_metadata.expected_action` (tool `name` + `arguments`, also parsed into `expected_arguments`), `tools` (schemas), `tool_names`; reference message / patch / pass rate in `named`. The prompt is the **list of Responses-API items, kept verbatim** (system prompt, messages, `function_call`, `function_call_output`) regardless of `prompt_format`; a text rendering is used only for filters, classification and dedup. `expected_action.name` must be one of the offered tools |
| `unit_tests` | `verifier_metadata.tests` ← configured paths, else a key-name heuristic (`*tests*`, `input_output`, …); format described (`stdio_io_lists`, `stdio_cases`, `code_snippets`, `unrecognized_*`) but **raw tests are kept unmodified**; `inputs`/`outputs` length mismatch is rejected |
| time/memory limits, entry point, checker | `verifier_metadata.named` when found |
| everything else | `verifier_metadata.extra_fields` (agent refs, sampling params, unknown columns): nothing verifier-related is discarded |

`verifier_type` is a per-source config value (`math_answer` / `unit_tests` / `tool_call_match`). Reward code must
implement each type it consumes; `tool_call_match` is NeMo-Gym's "single step tool use with argument comparison". GRPO records can only come from `role: rl`
sources (validator-enforced), so **CUDA SFT can never be labelled GRPO-ready.**

#### RL-Math-v2 placeholders
DAPO/Skywork-derived rows have an empty user turn, empty `question` and `expected_answer`, and
`_hf_question_placeholder = {mode: "exact", dataset, split, row, prefix|lead, suffix|trail}`. Such a row always takes the
placeholder branch; it is never rejected as `empty_prompt`.

* `extraction.resolve_hf_placeholders: true` (default): the external dataset is downloaded once per run
  (`hf_hub_download`, retried) and reduced to an in-memory row-index → (problem, answer) table. Identical rows share
  objects, so DAPO-Math-17k (1.79M rows, 17,405 distinct problems) is cheap. Datasets larger than
  `extraction.placeholder_max_memory_mb` are read lazily per parquet row group instead.
* The resolution mirrors NVIDIA's `fill_placeholders.py` (shipped in the dataset repo): mode `exact` →
  `prefix + question + suffix`; mode `canonical` → `lead + question + trail`. DAPO's own "Answer: $Answer"
  instruction wrapper is removed first (`placeholder_strip_patterns`, recorded in `provenance.placeholder_resolution`).
  One addition: a wrapper piece that asks for `\boxed` is skipped when the question itself already does.
* Answer: the row's own `expected_answer` if non-empty, else the external `reward_model.ground_truth` (then `answer`,
  `final_answer`, `solution`); Skywork's JSON-list ground truth (`'["41"]'`) is unwrapped to its first element. External answers set
  `provenance.answer_source = "external_placeholder"`. No answer anywhere → `no_expected_answer`.
* Resolved rows keep `needs_manual_check: true`. The external datasets' licenses (DAPO-Math-17k: apache-2.0;
  Skywork-OR1-RL-Data: none declared on its card → `unknown_license`) are listed in the report.
* With resolving disabled, the rows are rejected as `unresolved_hf_placeholder` and written in full to
  `quarantine/rl_math_v2/`.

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
  report.{json,md}  run_manifest.json       rewritten after every source (phase `source_done:<name>`)
```
`report.json` and `run_manifest.json` also hold `files_failed` (`{source, file, error, rows_read}` for every file or
`<config>/<split>` stream that could not be read to the end after retries) and `rows_read` per file/unit.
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
python -m nemotron_prep.cli run -c configs/default.yaml --resume       # retry only what failed (files_failed)
python -m nemotron_prep.cli run -c configs/default.yaml --resume --only rl_math_v2
```
* **Network failures.** Full runs download per_file sources with `hf_hub_download` (resumes partial downloads) and read the
  local copy; each download and each metadata call is retried 6 times with exponential backoff (≈2 min max) on HTTP 5xx/429,
  timeouts and connection resets. Streams (`auto` sources and sample runs) that break mid-file are reopened and skip the
  rows already yielded. Note that full runs need disk for the HF cache (Competitive-Programming-v2 alone is ~97 GB).
* **Exit codes.** `run` exits `2` if any file/unit is still failing after retries (`--allow-partial` accepts it);
  `validate` exits `1` if records are invalid **or** report.json lists load errors / failed files.
* **`--resume`** re-reads only the files/streams listed in `files_failed` (skipping the rows they already read), at the same
  pinned revision, appending new shards (`part-0000N`) and keeping the other sources' outputs, counters and dedup keys.
  `--only` (alias `--sources`) restricts which sources run.
* Sample mode streams only the first rows (per_file sources: spread over ≤ `sample_max_files` files), so no full download.
  Gated datasets need `HF_TOKEN`.

## 5b. Per-source options and `build` (expert datasets)

Source options in `configs/default.yaml`: `enabled: false` (skipped unless named with `--only`), `thinking`
(recorded in provenance), `row_filters` (`{field, op, value}`; ops eq/ne/gte/lte/gt/lt/in/not_in/empty/nonempty;
numeric strings compare as numbers; failures are `row_filter:<field>`), `drop_fields`, `response_code_fence`
(wraps bare-code responses), and `extraction:` (per-source override, e.g. `keep_system_prompt`). Test formats
detected: `stdio_cases`, `function_call_cases`, `assert_list`, `pytest_module`.

`run --naive` writes the N1 ablation input: no quality filters, no dedup, no per-prompt caps.

`build -c configs/experts.yaml` turns `out/` into `data/experts/<expert>/<pool>/{train,validation,test}.jsonl`
(plus `generation_*.jsonl` for RL pools), with `build_report.md` and `build_manifest.json`:

1. token lengths with the Qwen3 tokenizer and chat template (`transformers` required; `--tokenizer whitespace` for a dry run);
2. shortest response per problem (SFT) / one prompt per problem (RL);
3. held-out split by normalized problem hash, the same for every source and pool;
4. 13-gram decontamination of train against the benchmarks listed in the config and all held-out problems
   (benchmark files are downloaded with retries; a missing one is an error unless `--allow-missing-benchmarks`);
5. stratified, seeded, nested sampling (smaller budgets are prefixes of larger ones; `build.sample_rank`).

`build --naive` builds the SFT pools from `out_naive/` with truncation instead of dropping and no per-problem selection.
Problems shorter than 13 words are only caught by decontamination when their normalized text is identical.

## 6. Reproducibility and scale
Revisions are resolved to commit shas and used for every read; row order is deterministic; the dedup DB is rebuilt each run (kept on `--resume`); the
manifest stores the config hash and library versions. Streaming + SQLite dedup keep memory flat. 

## 7. Known limitations
* Exact dedup only (normalized whitespace/case). Near-duplicate and benchmark decontamination are not implemented.
* Length filters are in characters, not tokens.
* A non-transient load error (e.g. a schema `CastError`) still ends that (config, split) and is listed in `files_failed`;
  switch the source to `load_mode: per_file`.
* Running `run --only X` **without** `--resume` on an existing output directory starts fresh and can overwrite shards that
  other sources wrote to the same `<stage>/<domain>/` directory; use a separate `--out` or `--resume`.
* Heuristic classification and the GenRM label convention need validation on real data.
* Reasoning traces are kept by default, which may be unsuitable for a small model; set `extraction.reasoning: strip`.
* SFT-Math-v4 carries verified reference answers, which could seed GRPO math data; this is deliberately not done here
  (it would be a new verifier source, not an RL dataset).
