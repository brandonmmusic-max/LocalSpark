"""Unit tests for build_solospec_150m_prompts.py.

Uses the local DeepSeek-V4.1-Flash-1214 tokenizer together with synthetic local
JSONL fixtures mirroring the verified schemas of:
  - nvidia/Nemotron-Post-Training-Dataset-v2 (messages)
  - nvidia/Nemotron-Cascade-2-SFT-Data (messages + domain/source/generator)
  - nvidia/Nemotron-Cascade-2-RL-data (responses_create_params.input,
    responses_create_params.metadata.problem_statement for SWE-RL, prompt fallback)
"""

from __future__ import annotations
import os

import json
from pathlib import Path
import sys

import pytest

B200_DIR = Path(__file__).resolve().parent.parent
if str(B200_DIR) not in sys.path:
    sys.path.insert(0, str(B200_DIR))

import build_solospec_150m_prompts as bp

TOKENIZER_PATH = Path(os.environ.get("LOCALSPARK_BASE_MODEL", "deepseek-ai/DeepSeek-V4.1-Flash-1214"))


def test_mixture_specs_exact_nvidia_weights():
    weights = {s.name: s.weight for s in bp.MIXTURE_SPECS}
    assert weights == {
        "v2_math": 0.05,
        "v2_code": 0.05,
        "v2_chat": 0.05,
        "v2_stem": 0.05,
        "cascade2_sft": 0.40,
        "cascade2_rl": 0.40,
    }
    assert pytest.approx(sum(weights.values()), abs=1e-12) == 1.0
    # Default 150M continuation tokens / 1750 avg -> ~85,714 prompts (75K-100K range)
    target = bp.resolve_target_prompts(None, 150_000_000, 1750.0)
    assert 75_000 <= target <= 100_000

    quota_list = bp.allocate_quotas(100, [s.weight for s in bp.MIXTURE_SPECS])
    quotas = {s.name: q for s, q in zip(bp.MIXTURE_SPECS, quota_list)}
    assert quotas == {
        "v2_math": 5,
        "v2_code": 5,
        "v2_chat": 5,
        "v2_stem": 5,
        "cascade2_sft": 40,
        "cascade2_rl": 40,
    }


def test_extract_prompt_messages_all_verified_schemas():
    # 1. Nemotron-Post-Training-v2 / Cascade-2-SFT standard messages + trailing assistant strip
    rec_sft = {
        "domain": "math_notool",
        "source": "test",
        "messages": [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Compute 17 * 23."},
            {"role": "assistant", "content": "391"},
        ],
    }
    msgs, tools = bp.extract_prompt_messages(rec_sft)
    assert tools is None
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert msgs[-1]["content"] == "Compute 17 * 23."

    # 2. Cascade-2-RL IF-RL / MOPD / multi-domain-RL: responses_create_params['input'] + tools
    rec_rl_if = {
        "id": 1,
        "responses_create_params": {
            "input": [
                {"role": "system", "content": "Follow constraints."},
                {"role": "user", "content": "Write a 3-line haiku about GPUs."},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "calc",
                        "description": "Evaluate math",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ],
        },
    }
    msgs_if, tools_if = bp.extract_prompt_messages(rec_rl_if)
    assert len(msgs_if) == 2
    assert msgs_if[1]["content"] == "Write a 3-line haiku about GPUs."
    assert tools_if is not None and len(tools_if) == 1

    # 3. Cascade-2-RL SWE-RL: input=[] and problem_statement nested under metadata
    rec_swe = {
        "responses_create_params": {
            "input": [],
            "metadata": {
                "instance_id": "org__repo-123",
                "repo": "org/repo",
                "problem_statement": "Fix off-by-one bug in parser loop.",
            },
        },
        "agent_ref": {"name": "swe"},
    }
    msgs_swe, _ = bp.extract_prompt_messages(rec_swe)
    assert len(msgs_swe) == 1
    assert msgs_swe[0]["role"] == "user"
    assert "Fix off-by-one bug in parser loop." in msgs_swe[0]["content"]

    # 4. ShareGPT conversations + JSON-string tool call argument normalization
    rec_conv = {
        "conversations": [
            {"from": "human", "value": "Check weather in Louisville."},
            {
                "from": "gpt",
                "value": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "weather", "arguments": '{"city": "Louisville"}'},
                    }
                ],
            },
            {"from": "tool", "content": "72F sunny", "tool_call_id": "call_1"},
            {"from": "gpt", "value": "It is 72F and sunny."},
        ]
    }
    msgs_conv, _ = bp.extract_prompt_messages(rec_conv)
    assert msgs_conv[-1]["role"] == "tool"
    assert isinstance(msgs_conv[1]["tool_calls"][0]["function"]["arguments"], dict)

    # 5. Image placeholder inside plain text must be rejected cleanly
    rec_bad_img = {
        "messages": [{"role": "user", "content": f"Look at {bp.IMAGE_PLACEHOLDER} here"}]
    }
    assert bp.extract_prompt_messages(rec_bad_img) is None


@pytest.mark.skipif(not TOKENIZER_PATH.is_dir(), reason="requires local DeepSeek-V4.1 tokenizer")
def test_build_prompt_pool_end_to_end_real_dsv41_tokenizer(tmp_path: Path):
    """End-to-end offline pool build with exact 5/5/5/5/40/40 quotas, dedup, length filter, think_prob=0.5."""
    src_dir = tmp_path / "sources"
    src_dir.mkdir()
    out_dir = tmp_path / "pool_out"

    def write_jsonl(name: str, rows: list[dict]) -> str:
        p = src_dir / f"{name}.jsonl"
        with p.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        return str(p)

    # Create plenty of unique records per source plus duplicates, over-length, and under-length prompts
    local_sources = {}
    for split_name in ("v2_math", "v2_code", "v2_chat", "v2_stem"):
        rows = [
            {
                "messages": [
                    {"role": "user", "content": f"[{split_name}] Unique problem #{i}: explain step by step why prime {i*2+3} behaves in modular arithmetic."},
                    {"role": "assistant", "content": "Dummy answer to be stripped."},
                ]
            }
            for i in range(25)
        ]
        # Inject exact duplicate + too-long prompt (> 2048 tokens)
        rows.append(rows[0])
        rows.append({"messages": [{"role": "user", "content": "word " * 3000}]})
        local_sources[split_name] = write_jsonl(split_name, rows)

    sft_rows = [
        {
            "domain": "science",
            "source": "synthetic_sft",
            "messages": [
                {"role": "user", "content": f"[sft] Explain thermodynamic cycle variant #{i} with equations and boundary conditions."},
                {"role": "assistant", "content": "Stripped assistant turn."},
            ],
            "generator": "test",
        }
        for i in range(80)
    ]
    # Add cross-source duplicate matching v2_math #0
    sft_rows.append(
        {
            "domain": "math",
            "messages": [
                {"role": "user", "content": "[v2_math] Unique problem #0: explain step by step why prime 3 behaves in modular arithmetic."}
            ],
        }
    )
    local_sources["cascade2_sft"] = write_jsonl("cascade2_sft", sft_rows)

    rl_rows = []
    for i in range(40):
        rl_rows.append(
            {
                "id": f"if_{i}",
                "responses_create_params": {
                    "input": [
                        {"role": "user", "content": f"[rl-if] Draft a structured checklist for deployment scenario #{i} with exact constraints."}
                    ]
                },
            }
        )
    for i in range(40):
        rl_rows.append(
            {
                "responses_create_params": {
                    "input": [],
                    "metadata": {
                        "instance_id": f"repo__pkg-{i}",
                        "repo": "repo/pkg",
                        "problem_statement": f"[rl-swe] Resolve race condition #{i} in worker queue shutdown.",
                    },
                },
                "agent_ref": {"name": "swe"},
            }
        )
    local_sources["cascade2_rl"] = write_jsonl("cascade2_rl", rl_rows)

    manifest = bp.build_prompt_pool(
        output_dir=out_dir,
        tokenizer_name_or_path=str(TOKENIZER_PATH),
        target_prompts=100,
        min_prompt_len=8,
        max_prompt_len=2048,
        think_prob=0.5,
        reasoning_effort="high",
        seed=16341,
        shard_size=40,
        num_workers=4,
        local_sources=local_sources,
        overwrite=True,
    )

    assert manifest["actual_prompts"] == 100
    per_source_counts = {
        name: info["final_selected"] for name, info in manifest["sources"].items()
    }
    assert per_source_counts == {
        "v2_math": 5,
        "v2_code": 5,
        "v2_chat": 5,
        "v2_stem": 5,
        "cascade2_sft": 40,
        "cascade2_rl": 40,
    }

    shards = sorted(out_dir.glob("prompts_shard_*.jsonl"))
    assert len(shards) == 3  # 40 + 40 + 20 = 100
    records = []
    for shard in shards:
        with shard.open("r", encoding="utf-8") as f:
            for line in f:
                records.append(json.loads(line))
    assert len(records) == 100

    # Check dedup, length bounds, thinking split, and preservation of token 128799 (<｜System｜>)
    dedup_keys = set()
    thinking_count = 0
    saw_128799 = False
    for rec in records:
        assert 8 <= rec["prompt_len"] <= 2048
        assert len(rec["prompt_ids"]) == rec["prompt_len"]
        assert rec["messages"][-1]["role"] != "assistant"
        key = bp.prompt_dedup_key(rec["messages"])
        assert key not in dedup_keys
        dedup_keys.add(key)
        if rec["thinking"]:
            thinking_count += 1
            if bp.THINKING_SYSTEM_TOKEN_ID in rec["prompt_ids"]:
                saw_128799 = True

    assert 30 <= thinking_count <= 70, f"unexpected thinking count for think_prob=0.5: {thinking_count}"
    assert saw_128799, "DeepSeek-V4.1 thinking prompts should preserve token id 128799 (<｜System｜>)"
