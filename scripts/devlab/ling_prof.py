#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""ling_prof.py -- phase-split kernel profile of a served Ling under rocprofv3 --kernel-trace.
  send PORT MARKS    one ~4K-token prefill (max_tokens 1), then one 256-token decode; writes wall-clock marks
  report DIR MARKS   reads DIR/**/*kernel_trace.csv and prints, for the prefill and the decode window, the top
                     kernels by total GPU time (share, calls, mean us) and the GPU-busy fraction."""
import csv, glob, json, sys, time, urllib.request
from collections import defaultdict


def send(port, marks_path):
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    model = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=30).read())["data"][0]["id"]

    def ask(content, n):
        body = {"model": model, "temperature": 0, "max_tokens": n,
                "chat_template_kwargs": {"enable_thinking": False}, "messages": [{"role": "user", "content": content}]}
        req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(req, timeout=3600))["usage"]

    filler = "The harbor master logged each ship, its cargo and the tide at arrival. " * 300
    marks = {}
    time.sleep(2)
    marks["prefill"] = [time.time_ns()]
    u = ask("(profile prefill) " + filler + "\nSummarize in one word.", 1)
    marks["prefill"].append(time.time_ns())
    marks["prefill_tokens"] = u["prompt_tokens"]
    time.sleep(2)
    marks["decode"] = [time.time_ns()]
    u = ask("Write a long, detailed story about a lighthouse keeper. Plain prose.", 256)
    marks["decode"].append(time.time_ns())
    marks["decode_tokens"] = u["completion_tokens"]
    json.dump(marks, open(marks_path, "w"))
    print(f"PROF sent: prefill {marks['prefill_tokens']} tok, decode {marks['decode_tokens']} tok", flush=True)


def report(prof_dir, marks_path):
    marks = json.load(open(marks_path))
    files = glob.glob(f"{prof_dir}/**/*kernel_trace.csv", recursive=True)
    if not files:
        print(f"PROF no kernel_trace.csv under {prof_dir}")
        return
    rows = []
    for f in files:
        for r in csv.DictReader(open(f)):
            rows.append((int(r["Start_Timestamp"]), int(r["End_Timestamp"]), r["Kernel_Name"]))
    rows.sort()
    # rocprofv3 timestamps are CLOCK_MONOTONIC-ish ns; align by the gap pattern instead of wall clock:
    # the prefill window is the first busy burst after an idle >= 1.5 s, the decode window the next one.
    bursts, cur = [], [rows[0]]
    for r in rows[1:]:
        if r[0] - cur[-1][1] > 1_500_000_000:
            bursts.append(cur)
            cur = [r]
        else:
            cur.append(r)
    bursts.append(cur)
    bursts = [b for b in bursts if len(b) > 50]
    names = {"prefill": f"prefill {marks.get('prefill_tokens')} tok", "decode": f"decode {marks.get('decode_tokens')} tok"}
    for label, b in zip(("prefill", "decode"), bursts[-2:]):
        span = b[-1][1] - b[0][0]
        tot = defaultdict(int)
        cnt = defaultdict(int)
        busy = 0
        for s, e, n in b:
            tot[n] += e - s
            cnt[n] += 1
            busy += e - s
        print(f"PROF {names[label]}: window {span / 1e6:.0f} ms, GPU busy {busy / 1e6:.0f} ms ({100 * busy / span:.0f}%)")
        if label == "decode" and marks.get("decode_tokens"):
            print(f"PROF   per token: {span / 1e6 / marks['decode_tokens']:.2f} ms wall, {busy / 1e6 / marks['decode_tokens']:.2f} ms GPU")
        for n, t in sorted(tot.items(), key=lambda kv: -kv[1])[:14]:
            print(f"PROF   {100 * t / busy:5.1f}%  {t / 1e6:8.1f} ms  {cnt[n]:6d}x  {t / cnt[n] / 1e3:8.1f} us  {n[:90]}")


if __name__ == "__main__":
    if sys.argv[1] == "send":
        send(sys.argv[2], sys.argv[3])
    else:
        report(sys.argv[2], sys.argv[3])
