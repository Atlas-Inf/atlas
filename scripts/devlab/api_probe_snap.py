# SPDX-License-Identifier: AGPL-3.0-only
"""snapcmp.py URL OUT: greedy replies, time to first token and decode speed for short and long prompts, then a two-turn chat."""
import json, sys, time, urllib.request
U = sys.argv[1] + "/v1/chat/completions"
def go(msgs, out):
    b = dict(model="x", temperature=0, max_tokens=out, stream=True, stream_options=dict(include_usage=True), chat_template_kwargs=dict(enable_thinking=False), messages=msgs)
    t = time.time(); first = None; txt = ""; use = {}
    for l in urllib.request.urlopen(urllib.request.Request(U, json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=300):
        if l.startswith(b"data: {"):
            e = json.loads(l[6:]); use = e.get("usage") or use
            for c in e.get("choices", []):
                d = c["delta"].get("content") or ""
                if d and first is None: first = time.time()
                txt += d
    end = time.time(); n = use.get("completion_tokens", 0)
    return txt, use.get("prompt_tokens"), round((first - t) * 1000), round((n - 1) / (end - first), 1) if n > 1 else 0, (use.get("prompt_tokens_details") or {}).get("cached_tokens")
u = lambda s: dict(role="user", content=s)
log = lambda n: " ".join(f"Entry {k}: the {('red','blue','green','grey')[k*7%4]} crate weighs {k*37%91} kg." for k in range(n))
P = [("short", "Explain in one paragraph why the sky is blue.")] + [(f"long{n}", log(n) + f" What does the crate in entry {n//3} weigh, and which colour is it? Then summarise the log in two sentences.") for n in (60, 150, 420, 800)]
res = {}
for name, p in P:
    r = [go([u(p)], 160) for _ in range(3)]
    res[name] = r[0][0]; print(name, r[0][1], "tokens | same 3x:", len({x[0] for x in r}) == 1, "| TTFT ms", [x[2] for x in r], "| tok/s", [x[3] for x in r], flush=True)
m = [u(log(420) + " Remember this log. Reply OK.")]; a = go(m, 20); m += [dict(role="assistant", content=a[0]), u("What does the crate in entry 100 weigh?")]; b = go(m, 60)
res["turn2"] = b[0]; print("turn 2 |", b[1], "tokens, cached", b[4], "| TTFT ms", b[2], "|", b[0][:80].replace("\n", " "))
json.dump(res, open(sys.argv[2], "w"))
