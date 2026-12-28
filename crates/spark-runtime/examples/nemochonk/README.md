# NemoChonk Nano on SM121

This single-GPU example serves the original Mistral-format
[NemoChonk Nano 95B-A7B Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
shards through a private JSON-lines pipe. The caller owns tokenization, the
chat template, image decoding, context budgeting and scheduling. This example
does not register a model with the generic Atlas HTTP server.

## Build and test

Use the workspace Rust toolchain, CUDA 13 with SM121 support and a 128 GB
Spark. Set the CUDA library paths for your platform. From the Atlas root run

```bash
export ATLAS_TARGET_HW=gb10 ATLAS_TARGET_MODEL=nemochonk-nano
export ATLAS_TARGET_QUANT=mxfp4 CUDARC_CUDA_VERSION=13000
cargo build --locked --release -p spark-runtime --example nemochonk
cargo test --locked --release -p spark-runtime --example nemochonk -- --include-ignored --test-threads=1
```

Keep the verified checkpoint immutable. All four consolidated shards must
share one directory. Use one process per idle GPU. For the full BF16 head
and original dense and expert weights, run

```bash
echo '{"ids":[1],"max_tokens":1,"eos":2,"cache":false,"serial":false,"screen":false}' |
  target/release/examples/nemochonk "$CHECKPOINT" 32768 fidelity full
```

The first response reports readiness. Subsequent lines return generated IDs,
timings and cache counts or an error. The accelerated recipe uses
`NANO_PREFILL=32768 ... "$CHECKPOINT" 32768 flash draft` with
`"mtp":true,"screen":true,"cache":false`. It packs dense weights into
NVFP4 on the device, runs low-precision prompt GEMMs and refines a subset
of the vocabulary using the original weights. Both conversion and candidate
selection can change the result. A sampled request uses the full head,
no speculation and `"sample":[temperature,min_p]`.

With `NANO_LANES=2` through `4`, submit a JSON array of screened draft
requests. Set `stream` per request for committed chunks followed by a
final receipt. Keep the pipe local and trusted. There is no authentication
or input byte limit on stdin.

## Vision

Use Mistral Common to process the user content and obtain tokens and
normalized float32 CHW images in the same order. For each image, tile
non-overlapping 14 × 14 patches in row-major order and flatten each patch
as channel, y, x. Convert to little-endian BF16 with ties-to-even rounding.
The optional `images` array contains objects with `rows`, `cols` (patch
counts before merging), `patches` (lowercase hex) or `patches_b64`
(standard base64 of the packed BF16 bytes), and optional `hash` (64-char
SHA-256 hex of `rows_u64_le || cols_u64_le || bf16_bytes`). Once a hash
has been cached by the runner (reported via `vision_cached` until
`vision_evicted`), later turns may omit `patches`/`patches_b64` and send
only `rows`, `cols`, and `hash`. The model accepts up to 64 images. Each
side has 2–110 patches in steps of two. The processor emits one token 10
per 2 × 2 group, 12 after each row and 13 in place of the last 12. The
runner checks the full layout.

The first image loads the 30-layer BF16 Pixtral tower. Attention is
bidirectional within each image. The encoder uses Atlas cuBLASLt, RMSNorm
and Qwen ViT kernels, plus Nano's axial rotary positions, gated FFN,
2 × 2 merger and projector. One head of score storage bounds peak scratch.
Post-adapter BF16 features are cached in a bounded host LRU (`NANO_VISION_CACHE_MB`,
default 1024 MiB, `0` disables). Per-request device feature buffers are
allocated only for uncached images beyond the matched KV prefix and freed
when prefill completes. Projected features replace token embeddings in all
three residual streams across both single-lane and packed multi-lane
prefill chunks. Only overlapping prompt tiles use this map; they never
enter reusable graphs. Prefix caching (in-memory slots, NVMe spill, and
single-lane `--cache`) keys image placeholders with content-addressed IDs
derived from each image's SHA-256 (`vision_cache_key`), so identical
histories skip ViT encoding and reuse KV while distinct images of the
same resolution never collide.

## Completions, replay and prompt logprobs

Set `eos` to the vocabulary size (262144) for fixed-length decoding.
A string `cache_salt` partitions exact prefix reuse. Matching the token
prefix and salt restores the recurrent snapshot and reuses the matching
KV prefix. Requests with a different salt always start cold.

For causal prompt scores, pass `"logprobs":true` with a text prompt,
`max_tokens=1`, `screen=false`, `cache=false` and no sampling, draft or
stream. Each row scores the following token. The final row returns the
greedy completion and its score. The response includes `logprobs`,
`top_ids` and `top_logprobs`. The host prepends a null probability for
the first prompt token when serving echo. The running trunk retains the
selected serving precision. The vocabulary projection uses all original
BF16 head rows with FP32 scores and a stable log-sum-exp reduction.
It reuses attention scratch in bounded batches and never allocates a
prompt-length by vocabulary-sized logits matrix.

## Dynamic KV and continuous decoding

For the screened Flash draft recipe, set `NANO_KV_POOL=0` for automatic
sizing or set a token budget rounded to 16,384. `NANO_SESSION_SLOTS`
sets the number of active and idle prompt checkpoints, from the decode
lane count through 32. Keep `NANO_LANES` between one and four. A virtual
range holds nine planes at 1,280 bytes per token per plane, with physical
pages committed on demand. Startup captures prompt graphs and primes
up to two reclaimable pages per bank within a quarter of the budget.
Each GPU bank owns GDP, convolution,
rollback and prompt checkpoint state. Remapping fences the compute
stream. Static arrays and ordinary single commands still work when no
continuous requests are live.

Send a line like this to admit a request.

```json
{"tick":[{"tag":1,"scope":"project-a","req":{"ids":[1,3,1234,4],"max_tokens":32,"eos":2,"mtp":true,"screen":true,"serial":false,"cache":false,"stream":true}}]}
```

Assign unique integer tags. Each tick produces zero or more stream
events keyed by tag in the `lane` field, then one object with `done`,
`queued` and `kv_mapped_tokens`. Each completed entry contains its
`tag` and final `row`. Continue sending arrivals or `{"tick":[]}` until
all tags finish. To drop requests, name their tags in the next tick, as in
`{"tick":[],"cancel":[1]}`. Each one still finishes in `done`, with the
tokens it had. The slot keeps its prompt checkpoint, or the older one it
resumed from if prefill had not reached a new one. Tags that already
finished are ignored. An error aborts outstanding work. Drain before raw
or scoring requests; image requests run directly inside the continuous
scheduler alongside text lanes. The trusted owner must bound the input and
keep session scopes separate. Reuse checks both the exact token prefix
and scope. A checkpoint ends one token before the matched boundary
because priming the draft consumes the next token.

For disk overflow set `NANO_PREFIX_DIR` to a private absolute directory,
`NANO_PREFIX_GB` to a GiB budget and `NANO_PREFIX_NAMESPACE` to a
64-character SHA256 hex digest covering the model, executable and recipe.
The Atlas tier filesystem checks and positional I/O back local records.
Idle evictions and graceful stdin EOF write checkpoints. The checksum
covers their key, recurrent state and all nine KV planes. A read failure
triggers a cold prefill. Disk I/O runs on the owner at eviction and
restore, outside the decode graph. Treat the directory as private user
data. Only enable it on trusted local storage.
