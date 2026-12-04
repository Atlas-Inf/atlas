#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""q38_speed.py PORT LABEL [MODEL] -- the speed table of AMD's 2026-12 Strix Halo report, for any OpenAI server
(Atlas or llama.cpp), stdlib only so it runs on Windows and Linux alike:

  decode   C1, prose and code prompts, 512 tokens, 3 reps each: (completion_tokens - 1) / (wall - ttft), streamed
  prefill  cold 2K / 8K / 16K-token prompts of unique text (seeded, so no prefix-cache hit), max_tokens 1, 3 reps:
           prompt_tokens / client TTFT

Medians. Thinking off by request. Prints one line per row and a final TABLE line."""
import json, random, statistics, sys, time, urllib.request

port, label = sys.argv[1], sys.argv[2]
BASE = f"http://127.0.0.1:{port}"
MODEL = sys.argv[3] if len(sys.argv) > 3 else json.loads(urllib.request.urlopen(f"{BASE}/v1/models", timeout=30).read())["data"][0]["id"]
OFF = {"reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "none"}}
WORDS = ("river stone lantern harbor meadow copper signal winter orchard thunder canvas marble violet engine "
         "garden ladder silver window forest candle harvest compass anchor feather mirror island quiet").split()


def stream(messages, max_tokens):
    req = dict(model=MODEL, temperature=0, max_tokens=max_tokens, stream=True,
               stream_options={"include_usage": True}, messages=messages, **OFF)
    t0 = time.time(); first = None; usage = {}
    r = urllib.request.Request(f"{BASE}/v1/chat/completions", json.dumps(req).encode(), {"Content-Type": "application/json"})
    for raw in urllib.request.urlopen(r, timeout=3600):
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:") or line[5:].strip() == "[DONE]":
            continue
        o = json.loads(line[5:])
        if o.get("usage"):
            usage = o["usage"]
        for c in o.get("choices") or []:
            d = c.get("delta") or {}
            if first is None and (d.get("content") or d.get("reasoning_content") or d.get("tool_calls")):
                first = time.time()
    return t0, first or time.time(), time.time(), usage


def text(ntok, seed):
    rnd = random.Random(seed)
    return f"[{seed}] " + " ".join(rnd.choice(WORDS) for _ in range(int(ntok * 0.95)))


rows = {}
for kind, prompt in (("prose", "Write a calm, detailed essay about how lighthouses were staffed and maintained in the 1800s. Plain paragraphs only."),
                     ("code", "Write a Python module implementing an LRU cache with TTL expiry, thread safety, and unit tests using unittest. Code only.")):
    v = []
    for rep in range(3):
        t0, t1, t2, u = stream([{"role": "user", "content": f"({rep}) {prompt}"}], 512)
        n = u.get("completion_tokens") or 0
        if n > 1 and t2 > t1:
            v.append((n - 1) / (t2 - t1))
    rows[f"decode_{kind}"] = statistics.median(v) if v else float("nan")
    print(f"  [{label}] decode {kind}: {rows[f'decode_{kind}']:.1f} tok/s  all={[round(x, 1) for x in v]}", flush=True)
for ntok in (2048, 8192, 16384):
    v = []
    for rep in range(3):
        t0, t1, _, u = stream([{"role": "user", "content": text(ntok, 7919 * ntok + rep) + "\n\nReply with one word."}], 1)
        p = u.get("prompt_tokens") or ntok
        v.append(p / (t1 - t0))
    rows[f"prefill_{ntok}"] = statistics.median(v)
    print(f"  [{label}] prefill {ntok}: {rows[f'prefill_{ntok}']:.0f} tok/s  all={[round(x) for x in v]}", flush=True)
dec = statistics.mean([rows["decode_prose"], rows["decode_code"]])
print(f"TABLE {label} | decode {dec:.1f} (prose {rows['decode_prose']:.1f}, code {rows['decode_code']:.1f}) | "
      f"prefill 2K {rows['prefill_2048']:.0f} | 8K {rows['prefill_8192']:.0f} | 16K {rows['prefill_16384']:.0f}", flush=True)
