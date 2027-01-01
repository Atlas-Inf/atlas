# SPDX-License-Identifier: AGPL-3.0-only
"""split_kl.py dump URL OUT FILE... | compare A B: prompt log-probabilities of real text, and their KL between two servers."""
import json, math, sys, urllib.request
def dump(u, out, files):
    rows = []
    for f in files:
        b = dict(model="x", prompt=open(f, errors="replace").read()[:9000], max_tokens=1, temperature=0, echo=True, logprobs=5)
        r = json.load(urllib.request.urlopen(urllib.request.Request(u + "/v1/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=300))
        l = r["choices"][0]["logprobs"]; n = r["usage"]["prompt_tokens"]; rows.append(dict(lp=l["token_logprobs"][:n], top=l["top_logprobs"][:n]))
    json.dump(rows, open(out, "w")); print("dumped", sum(len(r["lp"]) for r in rows), "positions")
def compare(a, b):
    n = m = k = ag = x = y = 0
    for p, q in zip(json.load(open(a)), json.load(open(b))):
        for i in range(32, min(len(p["lp"]), len(q["lp"]))):
            s, t, u, v = p["lp"][i], q["lp"][i], p["top"][i], q["top"][i]
            if None in (s, t) or not u or not v: continue
            n += 1; m = max(m, abs(s - t)); x -= s; y -= t; fl = min(v.values())
            k += sum(math.exp(l) * (l - v.get(w, fl)) for w, l in u.items()); ag += max(u, key=u.get) == max(v, key=v.get)
    print(f"{n} positions | mean KL {k/n:.5f} | same top word {ag/n:.4f} | NLL {x/n:.4f} -> {y/n:.4f} | max shift {m:.3f}")
dump(sys.argv[2], sys.argv[3], sys.argv[4:]) if sys.argv[1] == "dump" else compare(sys.argv[2], sys.argv[3])
