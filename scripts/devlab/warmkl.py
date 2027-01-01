# SPDX-License-Identifier: AGPL-3.0-only
"""warmkl.py URL OUT: next-token top-20 log-probabilities after a fresh read of a prompt and after three repeats, for 12 prompts."""
import json, sys, math, urllib.request
U = sys.argv[1] + "/v1/chat/completions"
def go(text):
    b = dict(model="x", temperature=0, max_tokens=8, logprobs=True, top_logprobs=20, chat_template_kwargs=dict(enable_thinking=False), messages=[dict(role="user", content=text)])
    r = json.load(urllib.request.urlopen(urllib.request.Request(U, json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=120))
    c = r["choices"][0]["logprobs"]["content"][0]
    return {t["token"]: t["logprob"] for t in c["top_logprobs"]}, r["usage"]["prompt_tokens"], (r["usage"].get("prompt_tokens_details") or {}).get("cached_tokens") or 0
def kl(p, q):
    ks = [k for k in p if k in q]; return sum(math.exp(p[k]) * (p[k] - q[k]) for k in ks)
def top(p): return sorted(p.items(), key=lambda x: -x[1])[:2]
out = {}
for k in range(1, 13):
    p = f"Run {k}. " + " ".join(f"Entry {i}: crate {i*7%11} weighs {i*37%91} kg." for i in range(90)) + " ok" * k + " What does entry 40 weigh?"
    a, n, _ = go(p); reps = [go(p) for _ in range(3)]; out[p[:8]] = a
    t = top(a); g = t[0][1] - t[1][1]
    print(f"{n} tokens (mod 16 = {n%16:2}) | fresh top {t[0][0]!r} ahead by {g:.3f} | " + " ".join(f"[cached {c}: KL {kl(a,b):.4f}, max shift {max(abs(a[x]-b[x]) for x in [y[0] for y in t] if x in b):.3f}, top {top(b)[0][0]!r}]" for b, _, c in reps), flush=True)
json.dump(out, open(sys.argv[2], "w"))
