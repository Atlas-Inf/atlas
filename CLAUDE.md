# Claude context — Atlas Strix Qwen3.8 port

Read `AGENTS.md` first — it is the full contributor guide and applies to you.

## The MLPerf ST leg IS the Atlas bfcl-subset ST leg (62/10/10)

The MLPerf edge-agentic ST accuracy leg is DEFINED as the BFCL golden draw:
non_live 62 / live 10 / hallucination 10, subset_floor 25, n=995, seed 42,
temp 0, NO param overrides. Atlas's own runner IS that leg — running

    spark benchmark run bfcl-subset --url http://127.0.0.1:8081 --model <checkpoint>

with no overrides IS running the MLPerf ST leg. There is no separate MLPerf
ST gate, and the external harness (`inference-endpoint`, ~/endpoints) is an
alternative runner for the same leg, not a different gate. Do NOT confuse the
mix with 12/23/46 (the `results_st996_*` local experiment draw, n=1004 — not
MLPerf). Strix Qwen3.8-unsloth baseline on this leg: overall 84.22 /
normalized 83.68 (run-1788366618469517340.json, 2026-09-02, AzeezStrix,
preservation recipe — see kernels/strix-hip/qwen3.8-27b/BENCH.toml).

## Mandatory Cross-Platform E2E Integration Gate (Linux + Windows 11)

Before merging any key optimization or change touching launch paths, scripts,
configs (`MODEL.toml` / `KERNEL.toml`), or deployment plumbing, test it
end-to-end as a real consumer on **both** Linux (`strix` / DevLab runners) and
**native Windows 11 (`winbox`, always-on MSVC + TheRock host, or Windows
runner)**: native build (`./build-amd.sh` and `.\build-amd.ps1`), zero-override
serve (`./serve-amd.sh` and `.\serve-amd.ps1`), strict kernel audit (`0`
unresolved lookups), coherent thinking-on/off + exact tool call + prefill
checks. Never ship or merge changes that leave Windows uncompiled or untested.
