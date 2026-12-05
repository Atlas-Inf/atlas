"""Qwen4-35B-A3B-FP8 on transformers main + hub kernels. argv: snapshot_dir stage(smoke|perf) use_kernels(1|0)"""
import os, sys, time, collections, traceback
import torch
SNAP, STAGE, USE_K = sys.argv[1], sys.argv[2], sys.argv[3] == "1"
def P(*a): print(*a, flush=True)
def sync(): torch.cuda.synchronize()
P(f"# torch {torch.__version__} hip {torch.version.hip} dev {torch.cuda.get_device_name(0)} use_kernels={USE_K} STAGE={STAGE}")
free, tot = torch.cuda.mem_get_info(); P(f"# gpu mem free {free/2**30:.1f} / {tot/2**30:.1f} GiB")
import transformers, kernels
P(f"# transformers {transformers.__version__} kernels {kernels.__version__}")

# 1. which hub kernel repos resolve on this runner (mirror may lack some)
if USE_K:
    for repo, ver in (("kernels-community/fla", 3), ("kernels-community/mamba-ssm", 7), ("kernels-community/finegrained-fp8", 4)):
        t = time.time()
        try:
            k = kernels.get_kernel(repo, version=ver)
            P(f"# kernel-fetch OK {repo} v{ver} {time.time()-t:.1f}s -> {getattr(k,'__name__',k)} attrs={[a for a in dir(k) if not a.startswith('_')][:12]}")
        except Exception as e:
            P(f"# kernel-fetch FAIL {repo} v{ver}: {type(e).__name__}: {str(e)[:300]}")

# options: QWEN4_BLAS=cublaslt (hipBLASLt instead of rocBLAS), QWEN4_FIXED_CFG=W,S (one Triton config per
# finegrained-fp8 autotuner = no autotune), QWEN4_TAG names the generated-ids dump for cross-run comparison
if os.environ.get("QWEN4_BLAS"):
    torch.backends.cuda.preferred_blas_library(os.environ["QWEN4_BLAS"]); P(f"# preferred_blas_library={os.environ['QWEN4_BLAS']}")
if USE_K and os.environ.get("QWEN4_FIXED_CFG"):
    import triton
    from triton.runtime.autotuner import Autotuner
    from transformers.integrations.hub_kernels import lazy_load_kernel
    w, st = (int(x) for x in os.environ["QWEN4_FIXED_CFG"].split(","))
    kmod = lazy_load_kernel("finegrained-fp8"); pref = kmod.__name__
    seen = []
    for name, mm in list(sys.modules.items()):
        if name.startswith(pref):
            for an, obj in vars(mm).items():
                if isinstance(obj, Autotuner) and len(obj.configs) > 1 and id(obj) not in seen:
                    seen.append(id(obj)); n0 = len(obj.configs)
                    obj.configs = [triton.Config(dict(obj.configs[0].kwargs), num_warps=w, num_stages=st)]
                    P(f"# fixed-cfg {name.split('.')[-1]}.{an}: {n0} -> 1 (warps={w}, stages={st}) keys={obj.keys}")
    P(f"# fixed-cfg patched {len(seen)} autotuners")

from transformers import AutoTokenizer
# the tiktoken tokenizer at the repo root carries no chat template; tokenizer-compat/ does (same vocab, ids checked below)
tok = AutoTokenizer.from_pretrained(os.path.join(SNAP, "tokenizer-compat"))
P(f"# tokenizer {type(tok).__name__} vocab {len(tok)}")
t0 = time.time()
try:
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.bfloat16, device_map="cuda", use_kernels=USE_K)
except Exception as e:
    P(f"# AutoModelForCausalLM failed: {type(e).__name__}: {str(e)[:300]}")
    from transformers import AutoModelForImageTextToText
    m = AutoModelForImageTextToText.from_pretrained(SNAP, dtype=torch.bfloat16, device_map="cuda", use_kernels=USE_K)
sync()
P(f"load {time.time()-t0:.0f}s, alloc {torch.cuda.memory_allocated()/2**30:.1f} GiB, reserved {torch.cuda.memory_reserved()/2**30:.1f}, class {type(m).__name__}")
free, tot = torch.cuda.mem_get_info(); P(f"# gpu mem free after load {free/2**30:.1f} / {tot/2**30:.1f} GiB")
P("quant:", type(getattr(m, "hf_quantizer", None)).__name__)
cnt = collections.Counter(type(x).__name__ for x in m.modules())
P("# module classes:", {k: v for k, v in cnt.items() if any(s in k for s in ("FP8", "GatedDelta", "Experts", "Attention", "RMSNorm", "Conv"))})
try:
    P("# experts_implementation:", getattr(m.config.get_text_config(), "_experts_implementation", None), getattr(m.config, "_experts_implementation", None))
except Exception as e: P("# experts impl lookup failed", e)
src = collections.Counter()
for mod in m.modules():
    fm = getattr(mod.forward, "__func__", mod.forward); mm = getattr(fm, "__module__", "") or ""
    if mm and not mm.startswith(("transformers", "torch")):
        src[f"{type(mod).__name__} <- {mm.split('.')[0]}"] += 1
P("kernelized-modules:", dict(src) or "none")
mod = sys.modules[type(m).__module__]
for fn in ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule", "causal_conv1d_fn", "causal_conv1d_update", "causal_conv1d_forward"):
    f = getattr(mod, fn, None); P(f"# modeling.{fn}: {getattr(f,'__module__',None)} {type(f).__name__}")
for l in m.modules():
    if type(l).__name__.endswith("GatedDeltaNet"):
        P("# GDN instance dict keys:", [k for k in vars(l) if "gated" in k or "conv1d_" in k])
        P("# GDN instance fns:", {n: getattr(getattr(l, n, None), "__module__", None) for n in ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule", "causal_conv1d_fn", "causal_conv1d_update", "causal_conv1d_forward", "norm")}); break

# 2. count which non-transformers python functions actually ran (kernel path vs torch fallback)
SKIP = ("transformers", "torch", "builtins", "typing", "contextlib", "functools", "collections", "inspect", "abc", "numpy", "accelerate", "huggingface_hub", "threading", "logging", "warnings", "copy", "enum", "dataclasses", "re", "os", "weakref", "importlib", "tqdm", "tokenizers", "safetensors", "_weakrefset", "types", "operator", "itertools", "math", "time", "json", "sys", "__main__", "__future__")
def calls_during(fn):
    c = collections.Counter()
    def prof(frame, ev, arg):
        if ev == "call":
            g = frame.f_globals.get("__name__", "") or ""
            if g.split(".")[0] not in SKIP:
                c[f"{g}.{frame.f_code.co_name}"] += 1
    sys.setprofile(prof)
    try: fn()
    finally: sys.setprofile(None)
    return c

def enc_for(text):
    e = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, return_tensors="pt", return_dict=True, enable_thinking=False)
    return e.to("cuda")

def gen(e, n, min_new=0):
    sync(); t = time.time()
    g = m.generate(**e, max_new_tokens=n, min_new_tokens=min_new, do_sample=False)
    sync(); return g, time.time() - t

e = enc_for("Explain what a hash map is in two sentences.")
P(f"# prompt tokens {e['input_ids'].shape[1]}")
try:
    _, dt = gen(e, 2); P(f"PERF cold first generate (2 tok, includes triton autotune/compile) {dt:.1f}s")
    _, dt = gen(e, 2); P(f"PERF warm second generate (2 tok) {dt:.2f}s")
    c = calls_during(lambda: gen(e, 3))
    P("CALLS non-transformers/torch python funcs during 3-token generate:")
    hub = [(k, v) for k, v in c.items() if k.startswith(("_fla_", "_mamba_", "_finegrained", "_activation", "_causal")) and "decorators" not in k]
    for k, v in sorted(hub, key=lambda kv: -kv[1])[:30]: P(f"CALLS   {v:6d} {k}")
    P("CALLS triton autotuner.run calls:", c.get("triton.runtime.autotuner.run", 0), " jit.run:", c.get("triton.runtime.jit.run", 0))
except Exception:
    P("ERR", traceback.format_exc()[-1500:])

OUTDIR = os.environ.get("DEVLAB_OUT", "."); TAG = os.environ.get("QWEN4_TAG", "run"); IDS = {}
for p in ("Explain what a hash map is in two sentences.", "What is the capital of France? Answer in one word, then one fact.", "Write a Python function that returns the nth Fibonacci number."):
    try:
        e = enc_for(p); g, dt = gen(e, 64)
        n = g.shape[1] - e["input_ids"].shape[1]; IDS[p] = g[0, e["input_ids"].shape[1]:].tolist()
        P(f"[{n/dt:.2f} tok/s incl prefill, n={n}] {tok.decode(g[0, e['input_ids'].shape[1]:], skip_special_tokens=True)!r}")
    except Exception:
        P("ERR", traceback.format_exc()[-1500:])

import json
json.dump(IDS, open(os.path.join(OUTDIR, f"ids_{TAG}.json"), "w"))
for other in sorted(f for f in os.listdir(OUTDIR) if f.startswith("ids_") and f != f"ids_{TAG}.json"):
    o = json.load(open(os.path.join(OUTDIR, other)))
    for p, a in IDS.items():
        b = o.get(p); d = next((i for i, (x, y) in enumerate(zip(a, b or [])) if x != y), None)
        P(f"# compare {TAG} vs {other[4:-5]}: prompt {p[:20]!r} first divergence at token {d if d is not None else ('none' if b else 'n/a')} of {len(a)}")

if STAGE == "perf":
    try:
        e = enc_for("Count slowly from one upward.")
        _, t1 = gen(e, 1); g, tn = gen(e, 129, min_new=129)
        P(f"PERF decode {128/(tn-t1):.2f} tok/s (129 new tokens {tn:.1f}s, 1 token {t1:.2f}s)")
    except Exception:
        P("ERR", traceback.format_exc()[-1500:])
    base = "The quick brown fox jumps over the lazy dog. " * 2000
    for L in (512, 2048, 4096):
        try:
            ids = tok(base, return_tensors="pt")["input_ids"][:, :L].to("cuda")
            e = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
            torch.cuda.reset_peak_memory_stats()
            for tagw in ("first", "second"):
                _, dt = gen(e, 1)
                P(f"PERF prefill {L} tok ({tagw} call): {dt:.2f}s = {L/dt:.0f} tok/s, peak {torch.cuda.max_memory_allocated()/2**30:.1f} GiB")
        except Exception:
            P("ERR", traceback.format_exc()[-1200:]); break
    try:
        from torch.profiler import profile, ProfilerActivity
        e = enc_for("Count slowly from one upward.")
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as pr:
            gen(e, 12, min_new=12)
        for r in pr.key_averages().table(sort_by="self_device_time_total", row_limit=18, max_name_column_width=70).splitlines():
            P("TOP", r)
        mmrows = [r for r in pr.key_averages(group_by_input_shape=True) if r.key == "aten::mm"]
        mmrows.sort(key=lambda r: r.self_device_time_total, reverse=True)
        for r in mmrows[:12]:
            P(f"TOP mm shapes {r.input_shapes} calls {r.count} cuda_total {r.self_device_time_total/1000:.1f} ms avg {r.self_device_time_total/r.count:.0f} us")
    except Exception:
        P("ERR profiler", traceback.format_exc()[-800:])
P(f"peak {torch.cuda.max_memory_allocated()/2**30:.1f} GiB\nSMOKE-DONE")
