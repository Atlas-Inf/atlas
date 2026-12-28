#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""quantize_moe_experts_nvfp4.py SRC_DIR DST_DIR

Quantize the MoE experts of a BF16 checkpoint to NVFP4 and keep every other tensor as
it is. Takes the Qwen3.6-MoE layout (`mlp.experts.gate_up_proj [E, 2I, H]`,
`mlp.experts.down_proj [E, H, I]`, `mlp.shared_expert.*_proj.weight`) and writes
ModelOpt's: per expert `weight` U8 (E2M1, low nibble first), `weight_scale` E4M3 per 16
inputs, `weight_scale_2` F32. MiniCPM-V-4.7-35B-A3B goes from 70 GB to about 23 GB, for
devices that cannot hold the official 38 GB FP8 release while they requantize it.
"""
import json
import re
import shutil
import sys
from collections import OrderedDict
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

GROUP = 16
MIDPOINTS = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
SHARD_BYTES = 5 * 10**9
FUSED = re.compile(r"(.*\.mlp\.experts)\.(gate_up_proj|down_proj)$")
SHARED = re.compile(r".*\.mlp\.shared_expert\.(gate|up|down)_proj\.weight$")


def quantize(w):
    """[..., N, K] -> ModelOpt weight, weight_scale and weight_scale_2, one scale_2 per [N, K]."""
    blocks = w.float().unflatten(-1, (-1, GROUP))
    peak = blocks.abs().amax(-1)
    # The largest block lands on E4M3's maximum, 448.
    scale_2 = peak.amax((-1, -2)).clamp_min(1e-30) / (6 * 448)
    scale = (peak / (6 * scale_2[..., None, None])).to(torch.float8_e4m3fn)
    step = scale.float() * scale_2[..., None, None]
    q = blocks / torch.where(step > 0, step, 1.0)[..., None]
    code = torch.bucketize(q.abs(), MIDPOINTS.to(w.device)).to(torch.uint8)
    code = torch.where(q < 0, code | 8, code).flatten(-2)
    return code[..., 0::2] | code[..., 1::2] << 4, scale, scale_2


def dequantize(packed, scale, scale_2):
    grid = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], device=packed.device)
    code = torch.stack([packed & 15, packed >> 4], -1).flatten(-2).long()
    return grid[code] * scale.float().repeat_interleave(GROUP, -1) * scale_2[..., None, None]


class Writer:
    def __init__(self, dst):
        self.dst, self.shard, self.size, self.files = dst, {}, 0, []

    def add(self, name, tensor):
        tensor = tensor.cpu().contiguous().clone()
        self.shard[name] = tensor
        self.size += tensor.nbytes
        if self.size >= SHARD_BYTES:
            self.flush()

    def flush(self):
        if self.shard:
            path = self.dst / f"part-{len(self.files):05}.safetensors"
            save_file(self.shard, path, {"format": "pt"})
            self.files.append((path, list(self.shard), self.size))
            self.shard, self.size = {}, 0

    def finish(self):
        self.flush()
        weight_map = {}
        for i, (path, names, _) in enumerate(self.files, 1):
            final = f"model-{i:05}-of-{len(self.files):05}.safetensors"
            path.rename(self.dst / final)
            weight_map.update(dict.fromkeys(names, final))
        total = sum(size for _, _, size in self.files)
        index = {"metadata": {"total_size": total}, "weight_map": weight_map}
        (self.dst / "model.safetensors.index.json").write_text(json.dumps(index))
        return total


def main():
    src, dst = map(Path, sys.argv[1:])
    dst.mkdir(parents=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out, layers, worst = Writer(dst), OrderedDict(), 0.0

    def emit(prefix, w):
        """One projection of `prefix` (a list of modules, one per leading index of `w`)."""
        nonlocal worst
        packed, scale, scale_2 = quantize(w)
        error = (dequantize(packed, scale, scale_2) - w).square().sum((-1, -2)).sqrt()
        worst = max(worst, (error / w.float().square().sum((-1, -2)).sqrt()).max().item())
        for i, module in enumerate(prefix):
            out.add(f"{module}.weight", packed[i])
            out.add(f"{module}.weight_scale", scale[i])
            out.add(f"{module}.weight_scale_2", scale_2[i])
            layers[re.sub(r"(experts)\.\d+\..*", r"\1", module)] = {
                "quant_algo": "W4A16_NVFP4",
                "group_size": GROUP,
            }

    weight_map = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    for shard in sorted(set(weight_map.values())):
        with safe_open(src / shard, "pt") as f:
            for name in f.keys():
                w = f.get_tensor(name)
                if m := FUSED.match(name):
                    parts = {"down_proj": w}
                    if m[2] == "gate_up_proj":
                        parts = dict(zip(("gate_proj", "up_proj"), w.chunk(2, 1)))
                    for proj, part in parts.items():
                        emit([f"{m[1]}.{e}.{proj}" for e in range(len(part))], part.to(dev))
                elif SHARED.match(name):
                    emit([name.removesuffix(".weight")], w[None].to(dev))
                else:
                    out.add(name, w)
        print(f"{shard} done, worst relative error so far {worst:.4f}", flush=True)
    total = out.finish()
    if not layers:
        sys.exit(f"no fused MoE experts in {src}")

    for path in src.iterdir():
        if path.is_file() and ".safetensors" not in path.name and path.name != "config.json":
            shutil.copy2(path, dst)
    config = json.loads((src / "config.json").read_text())
    config["quantization_config"] = {
        "quant_method": "modelopt",
        "quant_algo": "MIXED_PRECISION",
        "quantized_layers": layers,
    }
    (dst / "config.json").write_text(json.dumps(config, indent=2))
    print(f"{total / 1e9:.1f} GB, worst relative error of a projection {worst:.4f}")


if __name__ == "__main__":
    main()
