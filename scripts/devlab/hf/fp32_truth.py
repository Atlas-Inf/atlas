"""Is the Atlas GDN kernel as accurate as transformers' own BF16 path? Both are measured against an FP32 run of
transformers' torch path (the closest thing to ground truth):
  * prefill: one forward over ~1.5k tokens of real text
  * decode : teacher-forced, one token at a time through the cache, over the FP32 model's own greedy continuations
             (exercises the decode kernel and cache handling), compared to FP32 logits at the same positions
argv: model  repo_path"""
import sys, gc
from pathlib import Path
import torch
import torch.nn.functional as F
from kernels import CUDAProperties, Device, LocalLayerRepository, ROCMProperties
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.integrations import hub_kernels as hk

MODEL, SRC = sys.argv[1], sys.argv[2]
DEV = (Device(type="rocm", properties=ROCMProperties(min_capability=115, max_capability=115)) if torch.version.hip
       else Device(type="cuda", properties=CUDAProperties(min_capability=121, max_capability=121)))
MAP = hk.get_kernel_mapping_transformers()
SAVED = dict(MAP)
GDN = {DEV: LocalLayerRepository(Path(SRC), layer_name="Qwen3_5GatedDeltaNet")}


def set_mapping(variant):  # "all": main's defaults + Atlas GDN; "no-gdn": main's defaults; "gdn-only": only Atlas GDN
    MAP.clear()
    if variant != "gdn-only":
        MAP.update(SAVED)
    MAP.pop("Qwen3_5GatedDeltaNet", None)
    if variant != "no-gdn":
        MAP["Qwen3_5GatedDeltaNet"] = GDN
tok = AutoTokenizer.from_pretrained(MODEL)
prompts = ["Explain what a hash map is in two sentences.", "Write a haiku about the ocean.",
           "List three prime numbers and explain why they are prime.",
           "What is the capital of France? Answer in one word, then give one fact about it.",
           "Write a Python function that reverses a linked list, with a short docstring.",
           "Summarize the plot of Romeo and Juliet in three sentences."]
long_ids = tok(open(hk.__file__).read()[:6000], return_tensors="pt").input_ids.cuda()


def enc(p):
    return tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, return_tensors="pt",
                                   return_dict=True, enable_thinking=False)["input_ids"].cuda()


def load(dtype, variant):
    kern = variant != "off"
    if kern:
        set_mapping(variant)
    m = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype, device_map="cuda", use_kernels=kern)
    x = next(x for x in m.modules() if type(x).__name__.endswith("GatedDeltaNet"))
    src = getattr(x.forward, "__func__", x.forward).__code__.co_filename
    assert (Path(SRC).resolve() in Path(src).resolve().parents) == (variant in ("all", "gdn-only")), src
    swapped = sorted({type(x).__name__ for x in m.modules() if "kernel" in str(getattr(getattr(x, "forward", None), "__module__", "")).lower() or "_ops" in str(getattr(getattr(x, "forward", None), "__module__", ""))})
    print(variant, "kernelized module types:", swapped, flush=True)
    return m.eval()


@torch.no_grad()
def decode_logits(m, prompt_ids, cont):  # prefill the prompt, then feed the continuation one token at a time
    out = m(input_ids=prompt_ids, use_cache=True)
    cache, logits = out.past_key_values, [out.logits[0, -1].float()]
    for t in cont[:-1]:
        out = m(input_ids=torch.tensor([[t]], device="cuda"), past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        logits.append(out.logits[0, -1].float())
    return torch.stack(logits).cpu()


@torch.no_grad()
def collect(m, conts=None):
    pre = m(input_ids=long_ids).logits[0].float().cpu()
    if conts is None:  # FP32 reference: its own greedy continuations
        conts = [m.generate(enc(p), max_new_tokens=96, do_sample=False)[0, enc(p).shape[1]:].tolist() for p in prompts]
    dec = [decode_logits(m, enc(p), c) for p, c in zip(prompts, conts)]
    return pre, dec, conts


def compare(name, ref, got):
    out = []
    for what, a, b in (("prefill", ref[0], got[0]), ("decode ", torch.cat(ref[1]), torch.cat(got[1]))):
        cos = F.cosine_similarity(a, b, dim=-1)
        kl = F.kl_div(b.log_softmax(-1), a.log_softmax(-1), log_target=True, reduction="none").sum(-1)
        top1 = (a.argmax(-1) == b.argmax(-1)).float().mean() * 100
        out.append(f"  {name:14s} {what} n={a.shape[0]:5d}: top-1 vs FP32 {top1:6.2f}%  mean KL {kl.mean():.2e}  "
                   f"p99 KL {kl.quantile(.99):.2e}  cos mean {cos.mean():.5f} min {cos.min():.5f}")
    return out


m = load(torch.float32, "off"); ref = collect(m); del m; gc.collect(); torch.cuda.empty_cache()
lines = [f"{MODEL} on {DEV.type}; reference = transformers torch path in FP32"]
import os
VARIANTS = (("torch BF16", "off"), ("hub, no GDN", "no-gdn"), ("Atlas GDN only", "gdn-only"), ("hub + Atlas", "all"))
if os.environ.get("GDN_ONLY"):
    VARIANTS = tuple(v for v in VARIANTS if v[1] in ("off", "gdn-only"))
for name, kern in VARIANTS:
    m = load(torch.bfloat16, kern); lines += compare(name, ref, collect(m, ref[2])); del m; gc.collect(); torch.cuda.empty_cache()
print("\n".join(lines), flush=True)
