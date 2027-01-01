# SPDX-License-Identifier: AGPL-3.0-only
"""aligncmp.py URL: send prompts of 16 consecutive lengths twice each; the repeat should come from the prefix cache at every length."""
import json, sys, time, urllib.request
U = sys.argv[1] + "/v1/chat/completions"
def go(text, out=24):
    b = dict(model="x", temperature=0, max_tokens=out, stream=True, stream_options=dict(include_usage=True), chat_template_kwargs=dict(enable_thinking=False), messages=[dict(role="user", content=text)])
    t = time.time(); first = None; txt = ""; use = {}
    for l in urllib.request.urlopen(urllib.request.Request(U, json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=120):
        if l.startswith(b"data: {"):
            e = json.loads(l[6:]); use = e.get("usage") or use
            for c in e.get("choices", []):
                d = c["delta"].get("content") or ""
                if d and first is None: first = time.time()
                txt += d
    return txt, use.get("prompt_tokens"), round((first - t) * 1000), (use.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
seen = {}; k = 0
while len(seen) < 16 and k < 40:
    k += 1
    p = f"Run {k}. " + " ".join(f"Entry {i}: crate {i*7%11} weighs {i*37%91} kg." for i in range(90)) + " ok" * k + " What does entry 40 weigh?"
    a = go(p); r = a[1] % 16
    if r in seen: continue
    b = go(p); seen[r] = b[3]
    print(f"{a[1]} tokens (length mod 16 = {r:2}) | first {a[2]} ms | repeat {b[2]} ms, {b[3]} cached | {'same' if a[0] == b[0] else 'DIFF ' + repr(a[0][:60]) + ' -> ' + repr(b[0][:60])}{'   <-- not reused' if b[3] == 0 else ''}", flush=True)
print("lengths not reused:", [r for r in sorted(seen) if not seen[r]], "of", len(seen))
