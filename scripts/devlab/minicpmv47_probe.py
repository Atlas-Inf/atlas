#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""minicpmv47_probe.py PORT -- MiniCPM-V-4.7 end-to-end check against a running server (any platform, stdlib only).
Text, thinking on/off, an exact tool call, one-crop and multi-crop images, two images, a follow-up turn about an
image, a long prompt with a buried fact, and decode/prefill speed. Exits 1 if any check fails."""
import base64, json, struct, sys, time, urllib.request, zlib

port = sys.argv[1]
BASE = f"http://127.0.0.1:{port}/v1"
MODEL = json.load(urllib.request.urlopen(f"{BASE}/models", timeout=30))["data"][0]["id"]
COLORS = {"red": (220, 30, 30), "blue": (30, 60, 220), "green": (20, 160, 60), "yellow": (240, 210, 20)}


def png(w, h, shapes):
    """White canvas with filled shapes: (kind, colour, cx, cy, half-size), all as fractions of the canvas."""
    rows = bytearray()
    for y in range(h):
        rows.append(0)
        row = bytearray(b"\xff" * (3 * w))
        for kind, colour, cx, cy, r in shapes:
            dy, rad = y - cy * h, r * min(w, h)
            if abs(dy) > rad:
                continue
            half = rad if kind == "square" else (rad * rad - dy * dy) ** 0.5
            a, b = max(0, int(cx * w - half)), min(w, int(cx * w + half))
            row[3 * a : 3 * b] = bytes(COLORS[colour]) * (b - a)
        rows += row
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    data = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    data += chunk(b"IDAT", zlib.compress(bytes(rows))) + chunk(b"IEND", b"")
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(data).decode()}}


def text(s):
    return {"type": "text", "text": s}


def ask(messages, n=300, think=False, **kw):
    if isinstance(messages, (str, list)) and not (isinstance(messages, list) and "role" in messages[0]):
        messages = [{"role": "user", "content": messages}]
    body = {"model": MODEL, "messages": messages, "temperature": 0, "max_tokens": n,
            "chat_template_kwargs": {"enable_thinking": think}, **kw}
    req = urllib.request.Request(f"{BASE}/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=600))
    return r["choices"][0]["message"], r["usage"], time.time() - t


failed = []


def check(name, ok, detail):
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}", flush=True)
    if not ok:
        failed.append(name)


def has(msg, *words):
    return all(w in (msg.get("content") or "").lower() for w in words)


def reasoning(msg):
    return msg.get("reasoning_content") or msg.get("reasoning") or ""


m, u, _ = ask("What is 17 * 23? Reply with the number only.")
check("thinking off", has(m, "391") and not reasoning(m), repr(m["content"])[:80])
m, u, _ = ask("A train leaves at 14:35 and arrives at 17:10. How many minutes is the trip?", 1500, think=True)
check("thinking on", has(m, "155") and len(reasoning(m)) > 20, f"{len(reasoning(m))} reasoning chars, {m['content']!r:.80}")
tool = {"type": "function", "function": {"name": "get_weather", "description": "Get the weather", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}}, "required": ["city", "unit"]}}}
m, u, _ = ask("What is the weather in Paris in celsius?", tools=[tool])
calls = [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in m.get("tool_calls") or []]
check("tool call", calls == [("get_weather", {"city": "Paris", "unit": "c"})], calls)

small = png(448, 448, [("circle", "blue", 0.3, 0.3, 0.18), ("square", "red", 0.7, 0.7, 0.18)])
wide = png(1800, 1200, [("square", "green", 0.15, 0.2, 0.12), ("circle", "yellow", 0.85, 0.8, 0.12)])
m, u, s = ask([small, text("List each shape with its colour.")])
check("one-crop image", has(m, "blue", "circle", "red", "square"), f"{u['prompt_tokens']} tokens {s:.1f}s {m['content']!r:.120}")
m, u, s = ask([wide, text("List each shape with its colour and which corner it is in.")])
check("multi-crop image", has(m, "green", "yellow", "left", "right"), f"{u['prompt_tokens']} tokens {s:.1f}s {m['content']!r:.160}")
m, u, _ = ask([text("First:"), small, text("Second:"), wide, text("Which image has a yellow circle, the first or the second? One word.")])
check("two images", has(m, "second"), repr(m["content"])[:80])
turn = [{"role": "user", "content": [small, text("What colour is the circle?")]}, {"role": "assistant", "content": "Blue."},
        {"role": "user", "content": "And the square? One word."}]
m, u, _ = ask(turn)
check("follow-up turn", has(m, "red"), repr(m["content"])[:80])

for run in (1, 2):
    filler = [f"Log {run}-{i}: valve {i * 7 % 97} was inspected, pressure {i * 13 % 211} kPa, no action." for i in range(300)]
    filler[140] = f"Log {run}-140: the vault code is KESTREL-{run}482."
    m, u, s = ask("\n".join(filler) + "\n\nWhat is the vault code? Reply with the code only.", 24)
    check(f"long prompt {run}", has(m, f"kestrel-{run}482"), f"{u['prompt_tokens']} tokens in {s:.2f}s ({u['prompt_tokens'] / s:.0f} tok/s incl. answer)")
rates = []
for p in ("Write a Python LRU cache with TTL and tests. Code only.", "Write a calm essay about lighthouses.", "Return a JSON array of 12 books with title, author, year, summary. JSON only."):
    _, _, t1 = ask(p + " ", 1)
    _, u, s = ask(p, 300)
    rates.append((u["completion_tokens"] - 1) / (s - t1))
print("SPEED  decode code/prose/json: " + " / ".join(f"{r:.1f}" for r in rates) + " tok/s", flush=True)
print("RESULT " + ("FAIL " + ", ".join(failed) if failed else "all checks passed"))
sys.exit(bool(failed))
