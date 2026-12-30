# SPDX-License-Identifier: AGPL-3.0-only
"""Long tool calls under a KV pool too small for all of them: each must come back whole and equal to its solo run."""
import json, sys, threading, time, urllib.request
U = sys.argv[4] + '/v1/chat/completions'; N, BLOCKS, OUT = map(int, sys.argv[1:4])
T = [dict(type='function', function=dict(name='write_file', description='Write a file', parameters=dict(type='object', properties=dict(path=dict(type='string'), content=dict(type='string')), required=['path', 'content'])))]
def go(i, res, out=None):
    pad = f'Log {i}: ' + ' '.join(f'entry {i}-{k} ok.' for k in range(PAD))
    b = dict(model='x', temperature=0, max_tokens=out or OUT, stream=True, stream_options=dict(include_usage=True), tools=T, chat_template_kwargs=dict(enable_thinking=False),
             messages=[dict(role='user', content=pad + f' Ignore the log. Call write_file with path n{i}.txt and as content the numbers from {i}00 to {i}00 plus 80, one per line.')])
    t = time.time(); args = ''; fin = None; txt = ''; use = 0
    try:
        for l in urllib.request.urlopen(urllib.request.Request(U, json.dumps(b).encode(), {'Content-Type': 'application/json'}), timeout=400):
            if l.startswith(b'data: {'):
                e = json.loads(l[6:])
                use = (e.get('usage') or {}).get('prompt_tokens') or use
                if 'error' in e: fin = 'ERROR ' + str(e['error'])[:80]
                for c in e.get('choices', []):
                    txt += c['delta'].get('content') or ''; fin = c.get('finish_reason') or fin
                    for x in c['delta'].get('tool_calls') or []: args += x['function'].get('arguments') or ''
    except Exception as e: fin = repr(e)[:80]
    res[i] = (args, fin, txt, time.time() - t, use)
def check(i, r):
    try: got = json.loads(r[0])['content'].split()
    except Exception as e: return f'BAD JSON {len(r[0])} chars'
    want = [str(i * 100 + k) for k in range(81)]
    return 'complete' if got == want else f'WRONG {len(got)} lines, first bad {next((k for k, (x, y) in enumerate(zip(got, want)) if x != y), min(len(got), len(want)))}'
def size(pad):
    global PAD; PAD = pad; r = {}; go(1, r, 1); return r[1][4]
def fit():
    """Entries per prompt so that N prompts just fit the pool and their replies do not."""
    want = (BLOCKS // N - 8) * 16; a, b = size(200), size(400); pad = 400 + (want - b) * 200 // (b - a)
    for _ in range(3): pad += (want - size(pad)) * 200 // (b - a)
    return pad


def text(r):
    try: return json.loads(r[0])["content"].split()
    except Exception: return [r[0][:60]]
def one(tag, solo, conc):
    res = {}
    if conc:
        ts = [threading.Thread(target=go, args=(i, res)) for i in range(1, N + 1)]
        for t in ts: t.start(); time.sleep(0.3)
        for t in ts: t.join()
    else:
        for i in range(1, N + 1): go(i, res)
    out = []
    for i in sorted(res):
        a, b = text(solo[i]), text(res[i])
        out.append("same" if a == b else f"DIFF {len(a)}->{len(b)} lines, solo talk={solo[i][2][:120]!r} talk={res[i][2][:240]!r} {res[i][1]}")
    print(tag, "|", " | ".join(out), flush=True)

assert BLOCKS < 2250, "pool too big: prompts would pass --max-seq-len"
PAD = fit(); ref = {}
for i in range(1, N + 1): go(i, ref)
print(ref[1][4], "tokens; solo", [check(i, ref[i]) for i in ref], flush=True)
assert all(ref[i][1]=="tool_calls" for i in ref), ref
for _ in range(int(sys.argv[5])): one("concurrent", ref, 1)
