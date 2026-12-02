"""Verify a patched Atlas GDN layers.py for re-enabling on transformers main (after #51621 commented the mapping
out): parity with the torch path (greedy, prompt lookup, long prefill), then the backward guard, model.train(),
and torch.compile. Registers the mapping entry the re-enable PR would add, pointed at a local build.
argv: model  repo_path"""
import sys, gc
from pathlib import Path
import torch
from kernels import LocalLayerRepository
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.integrations import hub_kernels as hk

MODEL = sys.argv[1]
SRC = sys.argv[2] if len(sys.argv) > 2 else "hub"
from kernels import CUDAProperties, Device, ROCMProperties

if torch.version.hip:
    DEV = Device(type="rocm", properties=ROCMProperties(min_capability=115, max_capability=115))
else:
    DEV = Device(type="cuda", properties=CUDAProperties(min_capability=121, max_capability=121))
if __import__("os").environ.get("GDN_ONLY"):  # drop main's other hub kernels (e.g. when their Hub trust check is down)
    hk.get_kernel_mapping_transformers().clear()
hk.get_kernel_mapping_transformers()["Qwen3_5GatedDeltaNet"] = {
    DEV: LocalLayerRepository(Path(SRC), layer_name="Qwen3_5GatedDeltaNet")
}
print("transformers", __import__("transformers").__version__, "torch", torch.__version__, "device", DEV, flush=True)
tok = AutoTokenizer.from_pretrained(MODEL)
prompts = [
    "Explain what a hash map is in two sentences.",
    "Write a haiku about the ocean.",
    "List three prime numbers and explain why they are prime.",
    "What is the capital of France? Answer in one word, then give one fact about it.",
    "Write a Python function that reverses a linked list, with a short docstring.",
    "Summarize the plot of Romeo and Juliet in three sentences.",
]
long_text = open(hk.__file__).read()[:6000]  # ~1.5k-token real-text prefill


def enc(p):
    return tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, return_tensors="pt",
                                   return_dict=True, enable_thinking=False).to("cuda")


def load(use_kernels):
    m = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda", use_kernels=use_kernels)
    mods = [x for x in m.modules() if type(x).__name__.endswith("GatedDeltaNet")]
    f = getattr(mods[0].forward, "__func__", mods[0].forward)
    print(f"[{'kern' if use_kernels else 'torch'}] {len(mods)} GDN layers, forward from {f.__module__} "
          f"({Path(f.__code__.co_filename).parent.parent.name}/{Path(f.__code__.co_filename).parent.name})", flush=True)
    return m


@torch.no_grad()
def run(m):
    greedy = [m.generate(**enc(p), max_new_tokens=96, do_sample=False)[0].tolist() for p in prompts]
    lookup = [m.generate(**enc(p), max_new_tokens=96, do_sample=False, prompt_lookup_num_tokens=4)[0].tolist()
              for p in prompts[:3]]
    ids = tok(long_text, return_tensors="pt").input_ids.cuda()
    logits = m(ids).logits[0].float().cpu()
    return greedy, lookup, logits, ids.shape[1]


ref_m = load(False)
ref = run(ref_m)


@torch.no_grad()
def margin(seq, pos):  # torch top1-top2 logit margin at the step that produced seq[pos]
    lg = ref_m(torch.tensor([seq[:pos]], device="cuda")).logits[0, -1].float()
    t = lg.topk(2).values
    return (t[0] - t[1]).item()


kern = load(True)
out = run(kern)


def gdn_src(m):
    x = next(x for x in m.modules() if type(x).__name__.endswith("GatedDeltaNet"))
    return getattr(x.forward, "__func__", x.forward).__code__.co_filename


assert Path(gdn_src(kern)).resolve().is_relative_to(Path(SRC).resolve()), gdn_src(kern)
# backward guard: a freshly loaded (eval-mode) kernelized model must raise in backward, not drop grads
ids = enc(prompts[0])["input_ids"]
with torch.no_grad():
    kern(input_ids=ids)
lg = kern(input_ids=ids).logits  # grad-enabled forward (eval loops without no_grad) must work
print("GUARD grad-enabled forward ok", flush=True)
try:
    kern(input_ids=ids, labels=ids).loss.backward()
    print("GUARD FAIL: eval-mode backward did not raise", flush=True)
except RuntimeError as e:
    print("GUARD eval-mode backward raised:", str(e)[:70], flush=True)
kern.zero_grad(set_to_none=True)
kern.train()
print("GUARD after train(): GDN forward from", Path(gdn_src(kern)).parent.name, flush=True)
kern(input_ids=ids, labels=ids).loss.backward()
missing = [n for n, p in kern.named_parameters() if p.requires_grad and p.grad is None]
print(f"GUARD after train(): {len(missing)} params without grad {missing[:3]}", flush=True)
kern.zero_grad(set_to_none=True)
kern.eval()
print("GUARD after eval(): GDN forward from", Path(gdn_src(kern)).parent.name, flush=True)
# torch.compile: the mapping requires compile compatibility
with torch.no_grad():
    eager = kern(input_ids=ids).logits.float()
    comp = torch.compile(kern)(input_ids=ids).logits.float()
print(f"COMPILE no_grad: cos {torch.nn.functional.cosine_similarity(eager.flatten(), comp.flatten(), dim=0):.6f}", flush=True)
try:
    torch.compile(kern)(input_ids=ids, labels=ids).loss.backward()
    print("COMPILE FAIL: compiled eval-mode backward did not raise", flush=True)
except Exception as e:
    print("COMPILE compiled eval-mode backward raised:", type(e).__name__, str(e)[:70], flush=True)
del kern; gc.collect(); torch.cuda.empty_cache()

for name, a_all, b_all in (("greedy", ref[0], out[0]), ("lookup", ref[1], out[1])):
    for i, (a, b) in enumerate(zip(a_all, b_all)):
        n0 = len(enc(prompts[i])["input_ids"][0])
        d = next((j for j, (u, v) in enumerate(zip(a, b)) if u != v), None)
        if d is None and len(a) == len(b):
            print(f"{name} p{i}: IDENTICAL {len(a) - n0}/{len(a) - n0}", flush=True)
        else:
            d = d if d is not None else min(len(a), len(b))
            print(f"{name} p{i}: diverge at gen token {d - n0}/{len(a) - n0}, torch margin {margin(a, d):.3f} | "
                  f"{tok.decode(b[n0:], skip_special_tokens=True)[:90]!r}", flush=True)
# control: how far does torch's OWN lookup drift from torch greedy, and at what margin?
for i in range(3):
    a, b = ref[0][i], ref[1][i]; n0 = len(enc(prompts[i])["input_ids"][0])
    d = next((j for j, (u, v) in enumerate(zip(a, b)) if u != v), None)
    print(f"CONTROL torch-lookup vs torch-greedy p{i}: " + ("IDENTICAL" if d is None else f"diverge at gen token {d - n0}, torch margin {margin(a, d):.3f}"), flush=True)
# lookup vs the same backend's own plain greedy (does rollback stay consistent?)
for i in range(3):
    print(f"kern lookup==kern greedy p{i}: {out[1][i] == out[0][i]} | torch lookup==torch greedy: {ref[1][i] == ref[0][i]}")
a, b = ref[2], out[2]
cos = torch.nn.functional.cosine_similarity(a, b, dim=-1)
print(f"PREFILL {ref[3]} tok: top1 agree {(a.argmax(-1) == b.argmax(-1)).float().mean() * 100:.2f}%, "
      f"cos mean {cos.mean():.5f} min {cos.min():.5f}, max|dlogit| {(a - b).abs().max():.3f}")
print("VERIFY-DONE", flush=True)
