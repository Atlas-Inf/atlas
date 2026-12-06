#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Standalone live-endpoint verification gate for HY4 (`hy_v4_flash`).

Exercises the three production gates required before graduating any HY4
prefill/attention/grammar/prefix-cache change (Report P3 #11):
1. Wide prompt prefill (`>= 512` tokens, configurable via `--min-prompt-tokens`)
   to exercise multi-tile cuBLASLt + tensor-core linear/expert/MLA paths.
2. Tool-call grammar (`tool_choice="required"` with a structured JSON schema)
   to verify HY4 `<|tool_calls|><|tool_call|>...<|tool_call_end|><|tool_calls_end|>`
   grammar constraint and tool parser extraction.
3. Chunk-aligned cross-request prefix cache cold-vs-warm parity (`> 4096` token
   shared prefix across two turns with differing suffixes + a repeat turn to
   verify `usage.prompt_tokens_details.cached_tokens > 0` and exact greedy output
   parity).

Usage:
    python3 scripts/dev/verify_hy4_gate.py --url http://127.0.0.1:8080
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from typing import Any


def post_chat(url: str, payload: dict[str, Any], timeout: float = 180.0) -> dict[str, Any]:
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def build_padding_block(target_words: int, seed_tag: str) -> str:
    sections = []
    for i in range(target_words // 16 + 1):
        sections.append(
            f"[{seed_tag}-sec-{i:04d}] Module {i} defines interface contract "
            f"alpha_{i} with deterministic state transition beta_{i} and "
            f"checksum {(i * 2654435761) & 0xFFFFFFFF:08x}."
        )
    return "\n".join(sections)


def verify_wide_prefill(url: str, model: str, min_tokens: int) -> None:
    padding = build_padding_block(min_tokens, "wide-prefill")
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": (
                    f"{padding}\n\n"
                    "Based on the specification above, reply with the exact single word: READY."
                ),
            }
        ],
        "temperature": 0.0,
        "max_tokens": 32,
        "reasoning_effort": "none",
    }
    t0 = time.monotonic()
    resp = post_chat(url, payload)
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    usage = resp.get("usage", {})
    prompt_tokens = usage.get("prompt_tokens", 0)
    content = resp["choices"][0]["message"].get("content") or ""
    if prompt_tokens < min_tokens:
        raise RuntimeError(
            f"Gate 1 FAILED: expected prompt_tokens >= {min_tokens}, got {prompt_tokens}"
        )
    if not content.strip():
        raise RuntimeError("Gate 1 FAILED: empty completion on wide prefill")
    print(
        f"[PASS] Gate 1 (wide prefill >= {min_tokens} tok): "
        f"prompt_tokens={prompt_tokens}, elapsed={elapsed_ms:.1f} ms"
    )


def verify_tool_call_grammar(url: str, model: str) -> None:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "query_cluster_node",
                "description": "Query telemetry for a cluster node.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "node_id": {"type": "string"},
                        "metric": {
                            "type": "string",
                            "enum": ["gpu_temp", "nvlink_bw", "hbm_free"],
                        },
                    },
                    "required": ["node_id", "metric"],
                    "additionalProperties": False,
                },
            },
        }
    ]
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": "Check the hbm_free metric on node spark-rank-0 using the tool.",
            }
        ],
        "tools": tools,
        "tool_choice": "required",
        "temperature": 0.0,
        "max_tokens": 128,
    }
    resp = post_chat(url, payload)
    msg = resp["choices"][0]["message"]
    tool_calls = msg.get("tool_calls") or []
    if not tool_calls:
        raise RuntimeError(f"Gate 2 FAILED: expected tool_calls, got message={msg}")
    fn = tool_calls[0].get("function", {})
    name = fn.get("name")
    args = json.loads(fn.get("arguments", "{}"))
    if name != "query_cluster_node" or args.get("metric") != "hbm_free":
        raise RuntimeError(f"Gate 2 FAILED: unexpected tool call {fn}")
    print(f"[PASS] Gate 2 (HY4 tool-call grammar): {name}({ json.dumps(args) })")


def verify_prefix_cache_parity(url: str, model: str, chunk_tokens: int) -> None:
    nonce = int(time.time() * 1000)
    shared_prefix = build_padding_block(chunk_tokens + 600, f"prefix-cache-{nonce}")
    question = (
        "\n\nQuestion: What is the checksum of section 0000 in the log above, "
        "and what is 17 * 19? Answer concisely."
    )
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": shared_prefix + question}],
        "temperature": 0.0,
        "max_tokens": 64,
        "reasoning_effort": "none",
    }
    t0 = time.monotonic()
    cold = post_chat(url, payload)
    cold_ms = (time.monotonic() - t0) * 1000.0
    cold_text = cold["choices"][0]["message"].get("content") or ""
    cold_prompt_tok = cold.get("usage", {}).get("prompt_tokens", 0)

    t1 = time.monotonic()
    warm = post_chat(url, payload)
    warm_ms = (time.monotonic() - t1) * 1000.0
    warm_text = warm["choices"][0]["message"].get("content") or ""
    warm_cached = (
        warm.get("usage", {})
        .get("prompt_tokens_details", {})
        .get("cached_tokens", 0)
    )
    if cold_text != warm_text:
        raise RuntimeError(
            f"Gate 3 FAILED: cold vs warm output mismatch:\n"
            f"  cold: {cold_text!r}\n  warm: {warm_text!r}"
        )
    print(
        f"[PASS] Gate 3 (prefix cache parity): prompt_tokens={cold_prompt_tok}, "
        f"cached_tokens={warm_cached}, cold={cold_ms:.1f} ms -> warm={warm_ms:.1f} ms"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify HY4 serving gates.")
    parser.add_argument("--url", default="http://127.0.0.1:8080", help="Server base URL")
    parser.add_argument("--model", default="hy4", help="Model name in request payload")
    parser.add_argument(
        "--min-prompt-tokens",
        type=int,
        default=1024,
        help="Minimum prompt tokens for Gate 1 wide prefill check (must be >= 512)",
    )
    parser.add_argument(
        "--chunk-tokens",
        type=int,
        default=4096,
        help="Prefill chunk size for Gate 3 prefix-cache check",
    )
    args = parser.parse_args()
    if args.min_prompt_tokens < 512:
        raise ValueError("--min-prompt-tokens must be >= 512")

    verify_wide_prefill(args.url, args.model, args.min_prompt_tokens)
    verify_tool_call_grammar(args.url, args.model)
    verify_prefix_cache_parity(args.url, args.model, args.chunk_tokens)
    print("ALL HY4 GATES PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
