# SPDX-License-Identifier: AGPL-3.0-only
"""Compile one Atlas kernel with the same flags as atlas-kernels/build.rs."""

import argparse
import hashlib
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

try:
    import tomllib
except ImportError:  # pragma: no cover - Python < 3.11 is unsupported upstream
    print("error: Python 3.11+ is required (tomllib)", file=sys.stderr)
    sys.exit(2)


def load_toml(path):
    if not path.is_file():
        return {}
    with path.open("rb") as f:
        return tomllib.load(f)


def strings(value):
    return [str(v) for v in value] if isinstance(value, list) else []


def parse_kernel_toml(path):
    data = load_toml(path / "KERNEL.toml")
    build = data.get("build", {})
    return {
        "extra": strings(build.get("extra_nvcc_flags", [])),
        "modules": {str(k): str(v) for k, v in data.get("modules", {}).items()},
        "kernel_nvcc": {
            str(k): strings(v)
            for k, v in build.get("kernel_nvcc_flags", {}).items()
        },
        "kernel_hip": {
            str(k): strings(v)
            for k, v in build.get("kernel_hipcc_flags", {}).items()
        },
        "base_quant": build.get("base_quant"),
    }


def merge_unique(base, extra):
    out = list(base)
    for flag in extra:
        if flag not in out:
            out.append(flag)
    return out


def resolve_target(root, target):
    parts = target.split("/")
    if len(parts) != 3:
        raise ValueError("--target must have form <hw>/<model>/<quant>")
    hw, model, quant = parts
    hw_dir = root / "kernels" / hw
    hw_data = load_toml(hw_dir / "HARDWARE.toml").get("hardware", {})
    if not hw_data:
        raise ValueError(f"missing or invalid {hw_dir / 'HARDWARE.toml'}")
    vendor = str(hw_data.get("vendor", "nvidia"))
    arch = str(hw_data["arch"])

    model_dir = hw_dir / model
    kernel_src_dir = hw_dir / str(load_toml(model_dir / "MODEL.toml").get("model", {}).get("kernel_source", model))
    model_kernel_dir = kernel_src_dir / quant
    local_kernel_dir = model_dir / quant
    local_kernel_dir = local_kernel_dir if kernel_src_dir != model_dir and local_kernel_dir.is_dir() else None

    base = parse_kernel_toml(hw_dir / "common")
    base_quant_dir = None
    base_quant = parse_kernel_toml(model_kernel_dir).get("base_quant")
    if base_quant:
        base_quant_dir = kernel_src_dir / str(base_quant)

    extra = list(base["extra"])
    modules = dict(base["modules"])
    kernel_flags = dict(base["kernel_hip" if vendor == "hip" else "kernel_nvcc"])
    for directory in [base_quant_dir, model_kernel_dir, local_kernel_dir]:
        if directory is None:
            continue
        parsed = parse_kernel_toml(directory)
        extra = merge_unique(extra, parsed["extra"])
        modules.update(parsed["modules"])
        kernel_flags.update(parsed["kernel_hip" if vendor == "hip" else "kernel_nvcc"])

    overlay_dirs = [base_quant_dir, model_kernel_dir, local_kernel_dir]
    overlay_dirs = [d for d in overlay_dirs if d is not None]
    return {
        "hw": hw,
        "model": model,
        "quant": quant,
        "vendor": vendor,
        "arch": arch,
        "extra": extra,
        "modules": modules,
        "kernel_flags": kernel_flags,
        "common": hw_dir / "common",
        "overlays": overlay_dirs,
    }


def source_closure(info):
    files = {}
    common = info["common"]
    if common.is_dir():
        for p in common.glob("*.cu"):
            files[p.stem] = p
    overlay = {}
    for directory in info["overlays"]:
        for p in directory.glob("*.cu"):
            if p.stem in overlay:
                raise ValueError(f"{p} shadows {overlay[p.stem]} from a base quant dir")
            overlay[p.stem] = p
    files.update(overlay)
    return files


def widen_warp_masks(src):
    calls = ["__shfl_sync(", "__shfl_up_sync(", "__shfl_down_sync(", "__shfl_xor_sync(", "__ballot_sync("]
    out = []
    i = 0
    while i < len(src):
        match = next((c for c in calls if src.startswith(c, i)), None)
        if match:
            out.append(match)
            i += len(match)
            while i < len(src) and src[i] in " \t":
                out.append(src[i])
                i += 1
            if src.startswith(("0x", "0X"), i):
                start = i
                i += 2
                while i < len(src) and src[i] in "0123456789abcdefABCDEF":
                    i += 1
                lit = src[start:i]
                suffix_start = i
                while i < len(src) and src[i] in "uUlL":
                    i += 1
                suffix = src[suffix_start:i]
                out.append(lit)
                out.append(suffix if "ll" in suffix.lower() else "ULL")
                continue
            continue
        if src.startswith("unsigned int ", i):
            end = src.find(";", i)
            if end != -1 and "__activemask()" in src[i:end]:
                out.append("unsigned long long ")
                i += len("unsigned int ")
                continue
        out.append(src[i])
        i += 1
    return "".join(out)


def anchor_relative_includes(src, src_dir):
    lines = []
    pattern = re.compile(r"^(\s*)#include \"(\.\./[^\"]+)\"(.*)$")
    for line in src.splitlines(keepends=True):
        m = pattern.match(line)
        if m:
            target = (src_dir / m.group(2)).resolve()
            if target.exists():
                line = f'{m.group(1)}#include "{target}"{m.group(3)}\n'
        lines.append(line)
    return "".join(lines)


def mirror_hip_source(source, mirror_root):
    src_dir = source.parent
    key = hashlib.sha256(str(src_dir).encode()).hexdigest()[:16]
    mirror_dir = mirror_root / key
    mirror_dir.mkdir(parents=True, exist_ok=True)
    for p in src_dir.iterdir():
        if not p.is_file() or p.suffix not in {".cu", ".cuh", ".h"}:
            continue
        try:
            text = p.read_text()
        except UnicodeDecodeError:
            continue
        transformed = anchor_relative_includes(widen_warp_masks(text), src_dir)
        dst = mirror_dir / p.name
        if not dst.exists() or dst.read_text() != transformed:
            dst.write_text(transformed)
    return mirror_dir / source.name


def compiler_path(env_name, names):
    configured = os.environ.get(env_name)
    if configured:
        return configured
    for name in names:
        found = shutil.which(name)
        if found:
            return found
    return names[0]


def command_for(info, source, output):
    stem = source.stem
    extra = info["extra"] + info["kernel_flags"].get(stem, [])
    if info["vendor"] == "nvidia":
        arch = info["arch"]
        if arch.startswith("sm_"):
            version = arch[3:]
            compute = f"compute_{version}"
            sass = f"sm_{version[:-1]}a" if version.endswith("f") else arch
            args = [
                "--fatbin", "-gencode", f"arch={compute},code={sass}",
                "-gencode", f"arch={compute},code={compute}", "-O3",
            ]
        else:
            args = ["--ptx", f"-arch={arch}", "-O3"]
        if platform.system() == "Windows":
            args.append("-std=c++17")
        args.extend(extra)
        if os.environ.get("ATLAS_KERNEL_NO_STRICT") != "1":
            args.extend(["--Werror", "all-warnings"])
        if os.environ.get("ATLAS_EXTRA_NVCC_FLAGS"):
            args.extend(os.environ["ATLAS_EXTRA_NVCC_FLAGS"].split())
        args.extend([str(source), "-o", str(output)])
        cuda_home = os.environ.get("CUDA_HOME")
        if cuda_home:
            nvcc = str(Path(cuda_home) / "bin" / "nvcc")
        else:
            nvcc = next((str(Path(p) / "bin" / "nvcc") for p in ["/usr/local/cuda", "/usr/local/cuda-13.0", "/usr/local/cuda-13"] if (Path(p) / "bin" / "nvcc").exists()), "nvcc")
        return [nvcc, *args]

    compat = os.environ.get("ATLAS_HIP_COMPAT_INCLUDE")
    if not compat:
        compat = str(Path(__file__).resolve().parent.parent / "crates" / "atlas-kernels" / "hip" / "compat")
    args = [
        "-x", "hip", "--genco", f"--offload-arch={info['arch']}", "-O3",
        f"-I{compat}", "-include", "hip/hip_runtime.h", "-include", "atlas_hip_cache_hints.h",
    ]
    if platform.system() == "Windows":
        args.extend(["-include", "atlas_hip_win_shims.h"])
    for flag in extra:
        if flag == "--fmad=false":
            args.append("-ffp-contract=off")
        elif flag == "--fmad=true":
            args.append("-ffp-contract=fast")
        elif flag.startswith("--fmad="):
            pass
        else:
            args.append(flag)
    args.extend([str(source), "-o", str(output)])
    hipcc = os.environ.get("ATLAS_HIPCC")
    if not hipcc:
        canonical = Path("/opt/rocm/bin/hipcc")
        hipcc = str(canonical) if canonical.exists() else (shutil.which("hipcc") or "hipcc")
    return [hipcc, *args]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("--target", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    ns = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    try:
        info = resolve_target(root, ns.target)
        closure = source_closure(info)
        ns.out.mkdir(parents=True, exist_ok=True)
        extension = "co" if info["vendor"] == "hip" else "fatbin"
        failed = False
        for requested in ns.sources:
            requested = requested.resolve()
            stem = requested.stem
            source = closure.get(stem, requested)
            if stem in closure:
                source = closure[stem]
            if not source.is_file():
                print(f"error: kernel source not found: {requested}", file=sys.stderr)
                failed = True
                continue
            module = info["modules"].get(stem, stem)
            output = ns.out / f"{module}.{extension}"
            compile_source = source
            mirror = None
            if info["vendor"] == "hip":
                mirror = tempfile.TemporaryDirectory(prefix="atlas-dev-hip-")
                compile_source = mirror_hip_source(source, Path(mirror.name))
            cmd = command_for(info, compile_source, output)
            if ns.dry_run:
                shown = " ".join(str(x) for x in cmd)
                print(f"DRY-RUN [{module}] {shown}")
                if mirror:
                    mirror.cleanup()
                continue
            started = time.monotonic()
            proc = subprocess.run(cmd)
            elapsed = time.monotonic() - started
            if mirror:
                mirror.cleanup()
            if proc.returncode != 0:
                print(f"error: compile failed for {source} (exit {proc.returncode})", file=sys.stderr)
                failed = True
                continue
            print(f"Compiled {output.name} in {elapsed:.2f}s → {output}")
        return 1 if failed else 0
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
