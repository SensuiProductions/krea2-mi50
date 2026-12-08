#!/usr/bin/env python3
"""Reliable multi-range resumable downloader for Comfy-Org/Krea-2 weights with LFS SHA256 verification."""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import time
import urllib.request

DATA_DIR = pathlib.Path(os.environ.get("KREA2_DATA_DIR", "/data/krea2-local"))
MODELS_DIR = pathlib.Path(os.environ.get("KREA2_COMFY_DIR", str(DATA_DIR / "ComfyUI"))) / "models"
PARTS_ROOT = DATA_DIR / "model_parts"
PROXY = os.environ.get("KREA2_PROXY") or os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY") or ""
REPO = "Comfy-Org/Krea-2"
CHUNK_SIZE = 32 * 1024 * 1024  # 32 MiB

# Priority order: VAE -> Text Encoder -> DiT -> remaining style LoRAs
FILES = [
    "vae/qwen_image_vae.safetensors",
    "text_encoders/qwen3vl_4b_int8_convrot.safetensors",
    "diffusion_models/krea2_turbo_int8_convrot.safetensors",
    "loras/krea2_style_reference.safetensors",
    "loras/krea2_darkbrush.safetensors",
    "loras/krea2_kidsdrawing.safetensors",
    "loras/krea2_softwatercolor.safetensors",
    "loras/krea2_retroanime.safetensors",
]

CLEAN_ENV = {
    k: v
    for k, v in os.environ.items()
    if k.lower() not in ("http_proxy", "https_proxy", "all_proxy", "no_proxy")
}


def fetch_repo_manifest() -> dict[str, dict]:
    op = urllib.request.build_opener(
        urllib.request.ProxyHandler({"http": PROXY, "https": PROXY} if PROXY else {})
    )
    url = f"https://huggingface.co/api/models/{REPO}/tree/main?recursive=true"
    with op.open(url, timeout=30) as r:
        items = json.loads(r.read().decode("utf-8"))
    out = {}
    for x in items:
        if x.get("type") == "file":
            lfs = x.get("lfs") or {}
            out[x["path"]] = {
                "size": int(lfs.get("size") or x.get("size") or 0),
                "sha256": lfs.get("oid") or "",
            }
    return out


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(buf)
    return h.hexdigest()


def download_chunk(rel_path: str, start: int, end: int, dest: pathlib.Path, use_modelscope: bool = True) -> int:
    expected = end - start + 1
    if dest.exists():
        if dest.stat().st_size == expected:
            return expected
        dest.unlink(missing_ok=True)
    ms_url = f"https://modelscope.cn/models/{REPO}/resolve/master/{rel_path}"
    hf_url = f"https://huggingface.co/{REPO}/resolve/main/{rel_path}"
    for attempt in range(1, 15):
        prefer_ms = use_modelscope and (attempt <= 10)
        url = ms_url if prefer_ms else hf_url
        proxy_args = ["--noproxy", "*"] if prefer_ms else (["--proxy", PROXY, "--noproxy", ""] if PROXY else [])
        tmp_part = dest.with_suffix(".part.tmp")
        tmp_part.unlink(missing_ok=True)
        cmd = [
            "curl", "-q", "-fLsS",
            *proxy_args,
            "--connect-timeout", "15",
            "--max-time", "300",
            "--speed-limit", "8192",
            "--speed-time", "30",
            "-r", f"{start}-{end}",
            "-o", str(tmp_part),
            url,
        ]
        res = subprocess.run(cmd, env=CLEAN_ENV, capture_output=True)
        if res.returncode == 0 and tmp_part.exists() and tmp_part.stat().st_size == expected:
            tmp_part.replace(dest)
            return expected
        tmp_part.unlink(missing_ok=True)
        time.sleep(min(15, attempt * 2))
    raise RuntimeError(f"Chunk {start}-{end} failed for {rel_path}")


def download_model(rel_path: str, size: int, expected_sha: str, workers: int = 16) -> None:
    dest = MODELS_DIR / rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == size:
        if not expected_sha or sha256_file(dest) == expected_sha:
            print(f"[model] already ok: {rel_path} ({size/1e9:.2f} GB)", flush=True)
            return
        print(f"[model] sha mismatch on existing {rel_path}, re-downloading...", flush=True)
        dest.unlink()

    pdir = PARTS_ROOT / rel_path.replace("/", "__")
    pdir.mkdir(parents=True, exist_ok=True)
    n_chunks = (size + CHUNK_SIZE - 1) // CHUNK_SIZE
    ranges = [(i, i * CHUNK_SIZE, min(size, (i + 1) * CHUNK_SIZE) - 1) for i in range(n_chunks)]

    t0 = time.monotonic()
    done_bytes = 0
    done_chunks = 0
    print(f"[model] start {rel_path} ({size/1e9:.2f} GB, {n_chunks} chunks, {workers} workers)", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {
            pool.submit(download_chunk, rel_path, s, e, pdir / f"{i:04d}.part"): (i, e - s + 1)
            for i, s, e in ranges
        }
        for fut in concurrent.futures.as_completed(futs):
            b = fut.result()
            done_bytes += b
            done_chunks += 1
            dt = max(time.monotonic() - t0, 0.001)
            if done_chunks == n_chunks or done_chunks % 8 == 0:
                mbps = done_bytes / dt / 1e6
                print(
                    f"[model] {rel_path}: {done_chunks}/{n_chunks} ({done_bytes/1e9:.2f}/{size/1e9:.2f} GB, {mbps:.2f} MB/s)",
                    flush=True,
                )

    print(f"[model] assembling & verifying SHA256 for {rel_path}...", flush=True)
    tmp = dest.with_suffix(dest.suffix + ".assembling")
    h = hashlib.sha256()
    with tmp.open("wb") as out:
        for i, _, _ in ranges:
            part_path = pdir / f"{i:04d}.part"
            with part_path.open("rb") as pf:
                for buf in iter(lambda: pf.read(8 * 1024 * 1024), b""):
                    h.update(buf)
                    out.write(buf)
    if tmp.stat().st_size != size:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Size mismatch for {rel_path}: {tmp.stat().st_size} != {size}")
    if expected_sha and h.hexdigest() != expected_sha:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"SHA256 mismatch for {rel_path}: {h.hexdigest()} != {expected_sha}")
    tmp.replace(dest)
    for i, _, _ in ranges:
        (pdir / f"{i:04d}.part").unlink(missing_ok=True)
    print(f"[model] DONE {rel_path} (sha256 verified, total {time.monotonic()-t0:.1f}s)", flush=True)


def main() -> None:
    manifest = fetch_repo_manifest()
    targets = sys.argv[1:] if len(sys.argv) > 1 else FILES
    for rel in targets:
        meta = manifest[rel]
        download_model(rel, meta["size"], meta["sha256"])
    print("[model] ALL REQUESTED MODELS READY", flush=True)


if __name__ == "__main__":
    main()
