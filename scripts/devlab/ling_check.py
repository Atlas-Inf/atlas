#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""ling_check.py PORT -- correctness checks for a served Ling-3.2-air (greedy, reasoning off):
  coherence   four prompts (prose / code / json / arithmetic), answers printed for a human read
  determinism each prompt twice: identical text
  batching    the arithmetic prompt 4x concurrently: every answer identical to the single-request one
  recall      a key buried at the start of ~3K and ~12K tokens of filler (MLA + KDA prefill, A16 grouped
              experts at >= 33 rows); the answer must contain it
Prints CHECK lines and a final LING-CHECK PASS/FAIL."""
import json, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

port = sys.argv[1]
URL = f"http://127.0.0.1:{port}/v1/chat/completions"
MODEL = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=30).read())["data"][0]["id"]


def ask(content, n=256):
    body = {"model": MODEL, "temperature": 0, "max_tokens": n, "reasoning_effort": "none",
            "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "none"},
            "messages": [{"role": "user", "content": content}]}
    t = time.time()
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=3600))
    msg = r["choices"][0]["message"]
    text = (msg.get("content") or "") + ("" if msg.get("content") else f"[reasoning] {msg.get('reasoning_content') or ''}")
    return text, r["usage"], time.time() - t


fails = []
PROMPTS = {
    "prose": "In three sentences, explain why the sky looks blue during the day.",
    "code": "Write a Python function is_prime(n) with a docstring. Code only.",
    "json": "Return a JSON object with keys name, capital and population for France. JSON only.",
    "math": "What is 17 * 23? Show the multiplication briefly, then give the result on its own line.",
}
answers = {}
for k, p in PROMPTS.items():
    a, u, dt = ask(p)
    b, _, _ = ask(p)
    answers[k] = a
    same = a == b
    print(f"CHECK coherence {k}: {u['completion_tokens']} tok in {dt:.1f}s | {a[:300]!r}", flush=True)
    print(f"CHECK determinism {k}: {'identical' if same else 'DIFFERENT'}", flush=True)
    if not same:
        fails.append(f"determinism {k}")
    if not a.strip():
        fails.append(f"empty {k}")
if "391" not in answers["math"]:
    fails.append("math answer lacks 391")
    print("CHECK math: 391 NOT in answer", flush=True)

with ThreadPoolExecutor(4) as ex:
    conc = list(ex.map(lambda _: ask(PROMPTS["math"])[0], range(4)))
same4 = sum(c == answers["math"] for c in conc)
print(f"CHECK batching: {same4}/4 concurrent answers identical to the single request", flush=True)
if same4 != 4:
    fails.append(f"batching {same4}/4")
    for c in conc:
        if c != answers["math"]:
            print(f"  differs: {c[:200]!r}", flush=True)

FILLER = ("The archive room held ledgers of grain shipments, weather notes and the names of ships that came "
          "and went through the harbor each season. ")
for reps, label in ((120, "~3K"), (480, "~12K")):
    key = f"K{reps * 7919 % 100000:05d}-ORCHID"
    doc = f"Remember this access code: {key}.\n\n" + FILLER * reps
    a, u, dt = ask(doc + "\n\nWhat is the access code given at the very start? Reply with the code only.", 32)
    ok = key in a
    print(f"CHECK recall {label}: prompt {u['prompt_tokens']} tok, {dt:.1f}s, {'found' if ok else 'MISSING'} | {a[:120]!r}",
          flush=True)
    if not ok:
        fails.append(f"recall {label}")

print(f"LING-CHECK {'PASS' if not fails else 'FAIL: ' + ', '.join(fails)}", flush=True)
sys.exit(1 if fails else 0)
