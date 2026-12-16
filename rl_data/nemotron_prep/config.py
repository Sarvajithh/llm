"""Configuration: defaults, merging, validation, hashing.

Every field-name guess lives here (or in the YAML), never in extraction code.
Candidate lists are tried in order; `inspect` reports which candidates actually hit.
"""
from __future__ import annotations

import copy
import hashlib
import json
from typing import Any, Dict, Optional

import yaml

DOMAINS = ("mathematics", "competitive_programming", "general_coding", "cuda_programming")
ROLES = ("sft", "preference", "rl")
VERIFIER_TYPES = ("math_answer", "unit_tests", "tool_call_match")
ROW_FILTER_OPS = {"eq", "ne", "gte", "lte", "gt", "lt", "in", "not_in", "empty", "nonempty"}

RUN_DEFAULTS: Dict[str, Any] = {
    "output_dir": "out",
    "format": "jsonl",                 # jsonl | parquet
    "compress": False,                 # gzip (jsonl only)
    "shard_size": 50_000,
    "streaming": True,
    "sample_per_source": None,         # small-sample test mode (rows read per source)
    "sample_max_files": 4,             # per_file mode: spread the sample over at most N files
    "dedup_backend": "sqlite",         # sqlite (disk, scales) | memory
    "hf_token_env": "HF_TOKEN",
    "emit_dpo_pending": True,          # SFT responses -> dpo_pending/ (NOT dpo/)
    "block_license_flags": [],         # e.g. ["non_commercial"]; blocked rows are counted, not hidden
    "rejection_samples_per_reason": 25,
    "quarantine_max_per_reason": 100_000,
    "max_responses_per_prompt_pending": 8,
    "max_pairs_per_prompt": None,
    "progress_every": 10_000,
    "naive": False,                    # N1 ablation data: no quality filters, no dedup, no per-prompt caps
    "per_file_download": "auto",       # auto (download unless --sample) | always | never (stream)
    "parquet_row_group_rows": 2_000,   # parquet output is written in row groups of this size
}

EXTRACTION_DEFAULTS: Dict[str, Any] = {
    "prompt_format": "text",           # text | messages
    "keep_system_prompt": False,       # recorded in provenance either way
    "max_context_turns": 2,            # user/assistant pairs kept when the last user turn is referential
    "referential_max_chars": 200,
    "min_standalone_chars": 25,
    "reasoning": "keep",               # keep (prepend <think>) | strip (counted in provenance)
    "allow_tool_trajectories": False,
    "resolve_hf_placeholders": False,  # see README "RL-Math-v2 placeholders"
    "placeholder_max_memory_mb": 8000, # external datasets above this are read lazily per row group
    "tool_trajectories": "reject",     # reject | final_answer_only (per-source override allowed)
    "tool_trajectory_require_code_block": True,
}

FILTER_DEFAULTS: Dict[str, Any] = {
    "min_prompt_chars": 10,
    "max_prompt_chars": 32_000,
    "min_response_chars": 20,
    "max_response_chars": 64_000,
    "max_replacement_char_ratio": 0.01,
    "reject_unbalanced_code_fence": True,
    "reject_unclosed_think": True,
    "reject_prompt_echo": True,
    "reject_identical_pair": True,
    "max_pair_length_ratio": None,     # e.g. 10.0 to drop wildly unbalanced pairs
}

PREFERENCE_DEFAULTS: Dict[str, Any] = {
    "strategies": ["explicit", "pairwise", "ranked"],
    "numeric_encoding": "signed",      # signed | winner_index (1 -> first, 2 -> second)
    "numeric_negative_prefers_first": True,   # HelpSteer3 convention; VERIFY for GenRM-v1
    "string_first_labels": ["a", "response1", "response_1", "first", "response a"],
    "string_second_labels": ["b", "response2", "response_2", "second", "response b"],
    "tie_labels": ["tie", "equal", "same", "0"],
    "min_strength": 1,
    "min_score_margin": 1.0,
    "judge_markers": [
        r"\[The Start of (?:Assistant )?[AB]",
        r"\[The Start of Response\s*\d",
        r"(?i)you are (?:an? )?(?:impartial|expert|helpful) (?:judge|evaluator|grader)",
        r"(?i)evaluate the (?:two )?responses",
        r"(?i)rank(?:ing)? the (?:two )?responses",
        r"(?i)which response is better",
        r"(?i)helpfulness score",
    ],
}

SOURCE_DEFAULTS: Dict[str, Any] = {
    "name": None,
    "hf_id": None,
    "role": None,                      # sft | preference | rl
    "domain_hint": "auto",             # one of DOMAINS or "auto"
    "verifier_type": None,             # rl only: math_answer | unit_tests
    "load_mode": "auto",               # auto (datasets streaming) | per_file (one schema per data file)
    "configs": None,
    "splits": None,
    "file_globs": None,
    "exclude_globs": None,
    "revision": None,                  # pin a commit sha for reproducibility; else resolved & recorded
    "license_override": None,
    "license_notes": None,
    "allow_cuda_override": True,
    "quarantine_reasons": ["unresolved_hf_placeholder", "genrm_unrecognized_structure"],
    "fields": {},
    "preference": {},
    "placeholder_strip_patterns": [],  # regexes removed from resolved external prompts
    "tool_trajectories": None,         # per-source override of extraction.tool_trajectories
    "subdomain_hint": None,            # fixed subdomain (overrides the keyword subdomain)
    "enabled": True,                   # false: skipped by `run` unless named with --only
    "thinking": None,                  # true: reasoning-mode data; false: plain answers (recorded in provenance)
    "row_filters": [],                 # [{field, op, value}]: rows failing any are rejected as row_filter:<field>
    "drop_fields": [],                 # dotted paths removed from every row before extraction (e.g. huge reference solutions)
    "response_code_fence": None,       # e.g. "python": wrap bare-code SFT responses in a fenced block
    "extraction": {},                  # per-source override of the global extraction settings
    "filters": {},                     # per-source override of the global filters
    "tool_trajectory_require_code_block": None,
}

_ID = ["id", "uuid", "problem_id", "question_id", "unique_id", "task_id", "sample_id"]
_META = ["data_source", "problem_source", "problem_type", "category", "subcategory", "tags",
         "difficulty", "platform", "language", "generator", "reasoning_mode", "topic",
         "contest", "expected_answer", "pass_rate", "model", "source_dataset"]

ROLE_FIELD_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "sft": {
        "id": _ID,
        "messages": ["messages", "conversations", "conversation"],
        "prompt": ["prompt", "problem", "question", "instruction", "query"],
        "response": ["response", "output", "generated_solution", "solution", "completion"],
        "reasoning": ["reasoning_content", "reasoning", "thinking"],
        "meta": _META,
        "license": ["license"],
    },
    "preference": {
        "id": _ID,
        "prompt": ["prompt", "context", "messages", "conversation"],
        "chosen": ["chosen", "chosen_response"],
        "rejected": ["rejected", "rejected_response"],
        "response_pairs": [["response1", "response2"], ["response_1", "response_2"], ["response_a", "response_b"]],
        "preference": ["overall_preference", "preference", "preference_label", "winner", "label"],
        "candidates": ["responses", "candidates", "completions"],
        "candidate_text_keys": ["response", "text", "content", "completion"],
        "score_keys": ["score", "reward", "rating", "overall_score"],
        "rank_keys": ["rank", "ranking"],
        "meta": _META,
        "license": ["license"],
    },
    "rl": {
        "id": _ID,
        "prompt_messages": ["responses_create_params.input", "messages"],
        "question": ["question", "problem", "prompt"],
        "expected_answer": ["expected_answer", "answer", "ground_truth", "reference_answer",
                            "verifier_metadata.expected_answer"],
        "tests": ["verifier_metadata.unit_tests", "unit_tests", "verifier_metadata.tests", "tests",
                  "test_cases", "verifier_metadata.test_cases", "verifier_metadata.input_output",
                  "input_output"],
        "verifier_named": {
            "time_limit": ["time_limit", "verifier_metadata.time_limit", "timeout"],
            "memory_limit": ["memory_limit", "verifier_metadata.memory_limit"],
            "entry_point": ["entry_point", "fn_name", "verifier_metadata.fn_name"],
            "checker": ["checker", "grader", "verifier_metadata.checker"],
        },
        "placeholder": ["_hf_question_placeholder", "_hf_placeholder", "hf_placeholder"],
        "tool_schemas": ["responses_create_params.tools", "tools"],              # tool_call_match only
        "expected_action": ["expected_action", "verifier_metadata.expected_action"],
        "json_fields": ["verifier_metadata"],
        "meta": _META,
        "license": ["license"],
    },
}


def deep_merge(base: Dict[str, Any], over: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def finalize_source(raw: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, Any]:
    s = deep_merge(SOURCE_DEFAULTS, raw)
    if not s["name"] or not s["hf_id"]:
        raise ValueError(f"source needs name and hf_id: {raw}")
    if s["role"] not in ROLES:
        raise ValueError(f"{s['name']}: role must be one of {ROLES}")
    if s["domain_hint"] != "auto" and s["domain_hint"] not in DOMAINS:
        raise ValueError(f"{s['name']}: bad domain_hint {s['domain_hint']}")
    if s["role"] == "rl" and s["verifier_type"] not in VERIFIER_TYPES:
        raise ValueError(f"{s['name']}: rl sources need verifier_type in {VERIFIER_TYPES}")
    if s["role"] != "rl" and s["verifier_type"]:
        raise ValueError(f"{s['name']}: only rl sources may declare a verifier_type")
    if s["load_mode"] not in ("auto", "per_file"):
        raise ValueError(f"{s['name']}: bad load_mode")
    s["fields"] = {**ROLE_FIELD_DEFAULTS[s["role"]], **(raw.get("fields") or {})}
    s["preference"] = deep_merge(cfg["preference"], raw.get("preference") or {})
    s["filters"] = deep_merge(cfg["filters"], raw.get("filters") or {})
    s["extraction"] = deep_merge(cfg["extraction"], raw.get("extraction") or {})
    for rf in s["row_filters"]:
        if rf.get("op", "eq") not in ROW_FILTER_OPS or "field" not in rf:
            raise ValueError(f"{s['name']}: bad row_filter {rf} (ops: {sorted(ROW_FILTER_OPS)})")
    return s


def load_config_dict(raw: Dict[str, Any], overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cfg = {
        "run": deep_merge(RUN_DEFAULTS, raw.get("run")),
        "extraction": deep_merge(EXTRACTION_DEFAULTS, raw.get("extraction")),
        "filters": deep_merge(FILTER_DEFAULTS, raw.get("filters")),
        "preference": deep_merge(PREFERENCE_DEFAULTS, raw.get("preference")),
    }
    cfg = deep_merge(cfg, overrides)
    names = set()
    cfg["sources"] = []
    for s in raw.get("sources", []):
        fs = finalize_source(s, cfg)
        if fs["name"] in names:
            raise ValueError(f"duplicate source name {fs['name']}")
        names.add(fs["name"])
        cfg["sources"].append(fs)
    if cfg["run"]["format"] not in ("jsonl", "parquet"):
        raise ValueError("run.format must be jsonl or parquet")
    if cfg["extraction"]["prompt_format"] not in ("text", "messages"):
        raise ValueError("extraction.prompt_format must be text or messages")
    if cfg["extraction"]["reasoning"] not in ("keep", "strip"):
        raise ValueError("extraction.reasoning must be keep or strip")
    for scope in [cfg["extraction"]] + cfg["sources"]:
        if scope.get("tool_trajectories") not in (None, "reject", "final_answer_only"):
            raise ValueError(f"tool_trajectories must be reject or final_answer_only, got {scope['tool_trajectories']!r}")
    return cfg


def load_config(path: str, overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return load_config_dict(yaml.safe_load(fh) or {}, overrides)


def config_hash(cfg: Dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:16]
