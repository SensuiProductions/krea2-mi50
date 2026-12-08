#!/usr/bin/env python3
"""Launch ComfyUI with native AMD gfx906 (MI50) INT8 ConvRot + Wave64 FlashAttention-2 ops.

Installs the gfx906 backend via a lightweight post-import hook on comfy_kitchen so torch
is NOT imported before ComfyUI's own startup initialization (zero warnings, zero source edits).
"""
from __future__ import annotations

import importlib.abc
import importlib.machinery
import os
import runpy
import sys
from pathlib import Path

COMFY_DIR = Path(
    os.environ.get(
        "KREA2_COMFY_DIR",
        str(Path(os.environ.get("KREA2_DATA_DIR", "/data/krea2-local")) / "ComfyUI"),
    )
)


class _ComfyKitchenPostImportHook(importlib.abc.MetaPathFinder):
    """Trigger gfx906_ops.install() right after comfy_kitchen finishes importing."""

    def __init__(self) -> None:
        self._active = False
        self._done = False

    def find_spec(self, fullname, path, target=None):
        if self._done or self._active or fullname != "comfy_kitchen":
            return None
        self._active = True
        try:
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
            if spec is None or spec.loader is None:
                return None
            orig_exec = spec.loader.exec_module

            def _wrapped_exec(module):
                orig_exec(module)
                self._done = True
                import gfx906_ops
                installed = gfx906_ops.install()
                print(
                    f"[krea2-local] gfx906_ops native HIP backend installed={installed} "
                    f"(INT8 ConvRot v_dot4_i32_i8 + Wave64 FlashAttention-2)",
                    flush=True,
                )

            spec.loader.exec_module = _wrapped_exec  # type: ignore[method-assign]
            return spec
        finally:
            self._active = False


def main() -> None:
    if not COMFY_DIR.is_dir():
        raise SystemExit(
            f"ERROR: ComfyUI directory not found at {COMFY_DIR}. "
            "Set KREA2_COMFY_DIR (or KREA2_DATA_DIR) before launching."
        )
    repo_dir = str(Path(__file__).resolve().parent)
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)
    os.chdir(COMFY_DIR)
    sys.path.insert(0, str(COMFY_DIR))

    # Default to --use-pytorch-cross-attention so ComfyUI routes attention through
    # our Wave64 fdot2 FlashAttention-2 hook (0.6 GB VRAM vs 3.7 GB sub_quad / 9 GB math).
    user_args = sys.argv[1:]
    attn_flags = {
        "--use-pytorch-cross-attention",
        "--use-split-cross-attention",
        "--use-quad-cross-attention",
        "--use-flash-attention",
        "--use-sage-attention",
    }
    if not any(a in attn_flags for a in user_args):
        user_args = ["--use-pytorch-cross-attention", *user_args]

    sys.argv = [str(COMFY_DIR / "main.py"), *user_args]
    sys.meta_path.insert(0, _ComfyKitchenPostImportHook())

    runpy.run_path(str(COMFY_DIR / "main.py"), run_name="__main__")


if __name__ == "__main__":
    main()
