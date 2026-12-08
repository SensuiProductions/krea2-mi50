#!/usr/bin/env python3
"""Build libkrea2_gfx906_ops.so using the self-contained ROCm 10.1 gfx906 toolchain."""
from __future__ import annotations

import os
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
DATA_DIR = pathlib.Path(os.environ.get("KREA2_DATA_DIR", "/data/krea2-local"))
ROCM = pathlib.Path(os.environ.get("ROCM_PATH", str(DATA_DIR / "rocm10.1/opt/rocm/core-10.1")))
CLANGXX = ROCM / "llvm/bin/clang++"
OUT = HERE / "libkrea2_gfx906_ops.so"
SRCS = [
    HERE / "gfx906_ops.hip",
    HERE / "gfx906_flash_attn.hip",
]


def main() -> None:
    if not CLANGXX.is_file():
        raise SystemExit(
            f"ERROR: ROCm clang++ not found at {CLANGXX}. "
            "Set ROCM_PATH (or KREA2_DATA_DIR) to a ROCm prefix containing llvm/bin/clang++."
        )
    cmd = [
        str(CLANGXX),
        "-x", "hip",
        "--offload-arch=gfx906",
        "-O3",
        "-fPIC",
        "-shared",
        "-Rpass-analysis=kernel-resource-usage",
        f"--rocm-path={ROCM}",
        f"-I{ROCM}/include",
        f"-L{ROCM}/lib",
        f"-Wl,-rpath,{ROCM}/lib",
        *[str(s) for s in SRCS],
        "-lamdhip64",
        "-o", str(OUT),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout)
        print(res.stderr, file=sys.stderr)
        raise SystemExit(res.returncode)
    for line in res.stderr.splitlines():
        if any(k in line for k in ("Function Name:", "VGPRs:", "ScratchSize", "Occupancy", "VGPRs Spill", "LDS Size", "warning:")):
            print(line.strip())
    print(f"[build] OK -> {OUT} ({OUT.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
