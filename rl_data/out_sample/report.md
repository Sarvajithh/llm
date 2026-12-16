# Preprocessing report

## Per-source counts

| source | read | candidates | accepted (by stage) | rejected | load errors |
|---|---|---|---|---|---|
| genrm_v1 | 200 | 0 | - | 200 | 0 |
| rl_coding_competitive | 200 | 200 | {'grpo': 200} | 0 | 0 |
| rl_math_v2 | 200 | 73 | {'grpo': 70} | 130 | 0 |
| sft_competitive_programming_v2 | 200 | 200 | {'dpo_pending': 63} | 137 | 0 |
| sft_cuda_v1 | 200 | 0 | - | 200 | 0 |
| sft_math_v4 | 200 | 200 | {'dpo_pending': 153} | 47 | 0 |
| sft_opencode_v1 | 200 | 17 | {'dpo_pending': 17} | 183 | 0 |

## Rejection reasons

| source | stage | reason | count |
|---|---|---|---|
| sft_cuda_v1 | dpo_pending | `tool_use_trajectory` | 200 |
| genrm_v1 | dpo | `genrm_judge_training_prompt` | 193 |
| sft_opencode_v1 | dpo_pending | `tool_use_trajectory` | 183 |
| sft_competitive_programming_v2 | dpo_pending | `response_too_long` | 137 |
| rl_math_v2 | grpo | `empty_prompt` | 127 |
| sft_math_v4 | dpo_pending | `response_too_long` | 47 |
| genrm_v1 | dpo | `genrm_unrecognized_structure` | 7 |
| rl_math_v2 | grpo | `duplicate_prompt` | 3 |

## Domain distribution

| stage | domain | subdomain | count |
|---|---|---|---|
| dpo_pending | competitive_programming | combinatorics | 3 |
| dpo_pending | competitive_programming | geometry | 3 |
| dpo_pending | competitive_programming | graph | 4 |
| dpo_pending | competitive_programming | greedy_sorting | 8 |
| dpo_pending | competitive_programming | implementation | 32 |
| dpo_pending | competitive_programming | math_number_theory | 3 |
| dpo_pending | competitive_programming | string | 10 |
| dpo_pending | general_coding | bug_fix | 8 |
| dpo_pending | general_coding | explanation | 5 |
| dpo_pending | general_coding | other | 4 |
| dpo_pending | mathematics | algebra | 29 |
| dpo_pending | mathematics | calculus_analysis | 20 |
| dpo_pending | mathematics | combinatorics | 4 |
| dpo_pending | mathematics | general | 57 |
| dpo_pending | mathematics | geometry | 9 |
| dpo_pending | mathematics | inequalities | 3 |
| dpo_pending | mathematics | linear_algebra | 12 |
| dpo_pending | mathematics | number_theory | 10 |
| dpo_pending | mathematics | probability_statistics | 9 |
| grpo | competitive_programming | combinatorics | 9 |
| grpo | competitive_programming | data_structures | 2 |
| grpo | competitive_programming | dynamic_programming | 2 |
| grpo | competitive_programming | geometry | 11 |
| grpo | competitive_programming | graph | 13 |
| grpo | competitive_programming | greedy_sorting | 21 |
| grpo | competitive_programming | implementation | 87 |
| grpo | competitive_programming | interactive | 1 |
| grpo | competitive_programming | math_number_theory | 17 |
| grpo | competitive_programming | string | 37 |
| grpo | mathematics | algebra | 6 |
| grpo | mathematics | calculus_analysis | 24 |
| grpo | mathematics | combinatorics | 5 |
| grpo | mathematics | functional_equations | 1 |
| grpo | mathematics | general | 26 |
| grpo | mathematics | linear_algebra | 4 |
| grpo | mathematics | number_theory | 2 |
| grpo | mathematics | probability_statistics | 2 |

## Source / license distribution (accepted records)

| stage | source | license | count |
|---|---|---|---|
| dpo_pending | sft_competitive_programming_v2 | cc-by-4.0 | 63 |
| dpo_pending | sft_math_v4 | cc-by-4.0 | 111 |
| dpo_pending | sft_math_v4 | cc-by-sa-4.0 | 42 |
| dpo_pending | sft_opencode_v1 | cc-by-4.0 | 17 |
| grpo | rl_coding_competitive | cc-by-sa-4.0 | 200 |
| grpo | rl_math_v2 | cc-by-4.0 | 70 |

### Source license resolution

| source | revision | license | resolved from | flags |
|---|---|---|---|---|
| genrm_v1 | `9c06d8c31f` | odc-by | dataset_card | - |
| rl_coding_competitive | `97c48c4886` | cc-by-sa-4.0 | dataset_card | ['share_alike'] |
| rl_math_v2 | `bef4ee9a51` | cc-by-4.0 | dataset_card | - |
| sft_competitive_programming_v2 | `ac78e38056` | cc-by-4.0+odc-by+mit | dataset_card | - |
| sft_cuda_v1 | `2cd2ec4a3c` | cc-by-4.0 | dataset_card | - |
| sft_math_v4 | `6ff59db36a` | cc-by-4.0+cc-by-sa-4.0 | dataset_card | ['share_alike'] |
| sft_opencode_v1 | `556d5237ac` | cc-by-4.0 | dataset_card | - |

### License flags on emitted records (review before redistribution/training)

- `dpo_pending|sft_math_v4|share_alike`: 42
- `grpo|rl_coding_competitive|share_alike`: 200

## GRPO verifier types

| domain | verifier_type | tests_format | count |
|---|---|---|---|
| competitive_programming | unit_tests | stdio_io_lists | 200 |
| mathematics | math_answer | - | 70 |

## Warnings
- sft_math_v4: license `cc-by-4.0+cc-by-sa-4.0` flags ['share_alike'] - Derived from Nemotron-Math-v2 problems (AoPS, Math StackExchange/MathOverflow). Parts of the Math-v2 family carry CC BY-SA terms; resolved license is taken from the dataset card at runtime.

- rl_coding_competitive: license `cc-by-sa-4.0` flags ['share_alike']
