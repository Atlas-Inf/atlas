# SPDX-License-Identifier: AGPL-3.0-only
"""Five requests writing lists while two long prompts load in small chunks and the pool runs dry: every reply must equal its solo run."""
import json, sys, threading, time, urllib.request
BLOCKS, U, ROUNDS, SLACK = int(sys.argv[1]), sys.argv[2] + "/v1/chat/completions", int(sys.argv[3]), int(sys.argv[4])
A = 5
def go(i, text, out, res, live=None):
    b = dict(model="x", temperature=0, max_tokens=out, stream=True, stream_options=dict(include_usage=True), chat_template_kwargs=dict(enable_thinking=False), messages=[dict(role="user", content=text)])
    txt = ""; fin = None; use = 0
    try:
        for l in urllib.request.urlopen(urllib.request.Request(U, json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=300):
            if l.startswith(b"data: {"):
                e = json.loads(l[6:]); use = (e.get("usage") or {}).get("prompt_tokens") or use
                if "error" in e: fin = "ERROR " + str(e["error"])[:90]
                for c in e.get("choices", []):
                    t = c["delta"].get("content") or ""; txt += t; fin = c.get("finish_reason") or fin
                    if live is not None and t: live[i] = live.get(i, 0) + 1
    except Exception as e: fin = repr(e)[:90]
    res[i] = (txt, fin, use)
short = lambda i: f"Write the numbers from {i}001 to {i}060, one per line, and nothing else."
def long(i, pad): return f"Log {i}: " + " ".join(f"entry {i}-{k} ok." for k in range(pad)) + f" Ignore the log. Write the numbers from {i}001 to {i}010, one per line, and nothing else."
def size(text): r = {}; go(0, text, 1, r); return r[0][2]
s = size(short(1)); a, b = size(long(7, 200)), size(long(7, 400)); per = (b - a) / 200
held = A * ((s + 60) // 16 + 1)
want = ((BLOCKS - held - SLACK) // 2) * 16 - 16
assert want < 12000, want
pad = int(400 + (want - b) / per)
for _ in range(3): pad += int((want - size(long(7, pad))) / per)
texts = {i: short(i) for i in range(1, A + 1)}; texts.update({i: long(i, pad) for i in (7, 8)})
ref = {}
for i, t in texts.items(): go(i, t, 1200 if i <= A else 100, ref)
print("long prompt", ref[7][2], "tokens, wanted", want, "; solo", [(len(ref[i][0].split()), ref[i][1]) for i in texts], flush=True)
assert all(r[1] == "stop" for r in ref.values()), "a solo run did not finish"
for _ in range(ROUNDS):
    res, live = {}, {}
    ts = [threading.Thread(target=go, args=(i, texts[i], 1200, res, live)) for i in range(1, A + 1)]
    for t in ts: t.start()
    while len(live) < A or min(live.values()) < 10: time.sleep(0.02)
    ls = [threading.Thread(target=go, args=(i, texts[i], 300, res)) for i in (7, 8)]
    for t in ls: t.start()
    for t in ts + ls: t.join()
    print("beside two prompts |", " | ".join("same" if res[i][0] == ref[i][0] else f"DIFF {len(ref[i][0].split())}->{len(res[i][0].split())} {res[i][1]}" for i in texts), flush=True)
