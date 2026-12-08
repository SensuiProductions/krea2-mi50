#!/usr/bin/env python3
"""Download and unpack ROCm 10.1 gfx906 private prefix + PyTorch 2.14.1 gfx906 wheels (multi-range over proxy)."""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import pathlib
import subprocess
import time
import zipfile

BASE = pathlib.Path(os.environ.get("KREA2_DATA_DIR", "/data/krea2-local"))
PKG_INDEX = BASE / "gfx906-Packages"
DEB_DIR = BASE / "debs"
ROCM_PREFIX = BASE / "rocm10.1"
WHEEL_DIR = BASE / "wheels"
PARTS_DIR = BASE / "parts"

TARGET_VERSION = "10.1.0-gfx906+20261018172427"
APT_BASE = "https://s3.arkprojects.space/apt-gfx906/ubuntu/"
WHL_BASE = "https://s3.arkprojects.space/py-gfx906/rocm10.1/torch-v2.14.1+gfx906.20261018172427/"
WHEELS = [
    "torch-2.14.1+gfx906.20261018172427-cp312-cp312-linux_x86_64.whl",
    "torchvision-0.29.0+gfx906.20261018172427-cp312-cp312-linux_x86_64.whl",
    "torchaudio-2.11.0+gfx906.20261018172427-cp312-cp312-linux_x86_64.whl",
]

# Focused closure: runtime + blas + dnn + fft + rand + sparse + solver + rccl + amdsmi + headers + llvm
ROOT_PACKAGES = [
    "amdrocm-base10.1",
    "amdrocm-runtime10.1",
    "amdrocm-runtime-dev10.1",
    "amdrocm-blas10.1-gfx906",
    "amdrocm-blas-dev10.1",
    "amdrocm-dnn10.1-gfx906",
    "amdrocm-dnn-dev10.1",
    "amdrocm-fft10.1-gfx906",
    "amdrocm-rand10.1-gfx906",
    "amdrocm-sparse10.1-gfx906",
    "amdrocm-solver10.1-gfx906",
    "amdrocm-rccl10.1-gfx906",
    "amdrocm-amdsmi10.1",
    "amdrocm-hipfile10.1",
    "amdrocm-llvm10.1",
    "amdrocm-llvm-dev10.1",
]

PROXY = os.environ.get("KREA2_PROXY") or os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY") or ""
PROXY_ARGS = ["--proxy", PROXY, "--noproxy", ""] if PROXY else []
CHUNK_SIZE = 16 * 1024 * 1024  # 16 MiB per range chunk

CLEAN_ENV = {
    k: v
    for k, v in os.environ.items()
    if k.lower() not in ("http_proxy", "https_proxy", "all_proxy", "no_proxy")
}


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def probe_size(url: str) -> int:
    cmd = [
        "curl", "-q", "-fLsSI",
        *PROXY_ARGS,
        "--connect-timeout", "15", "--max-time", "30",
        url,
    ]
    res = subprocess.run(cmd, env=CLEAN_ENV, capture_output=True, text=True, check=True)
    size = -1
    for line in res.stdout.splitlines():
        if line.lower().startswith("content-length:"):
            size = int(line.split(":", 1)[1].strip())
    if size <= 0:
        raise RuntimeError(f"Could not determine Content-Length for {url}")
    return size


def fetch_range(url: str, start: int, end: int, dest: pathlib.Path) -> None:
    expected = end - start + 1
    if dest.exists() and dest.stat().st_size == expected:
        return
    for attempt in range(1, 8):
        have = dest.stat().st_size if dest.exists() else 0
        if have == expected:
            return
        if have > expected:
            dest.unlink(missing_ok=True)
            have = 0
        cur_start = start + have
        cmd = [
            "curl", "-q", "-fLsS",
            *PROXY_ARGS,
            "--connect-timeout", "15",
            "--max-time", "600",
            "--speed-limit", "4096",
            "--speed-time", "60",
            "-r", f"{cur_start}-{end}",
            url,
        ]
        res = subprocess.run(cmd, env=CLEAN_ENV, capture_output=True)
        if res.returncode == 0 and len(res.stdout) == (end - cur_start + 1):
            with dest.open("ab") as f:
                f.write(res.stdout)
            if dest.stat().st_size == expected:
                return
        time.sleep(min(15, attempt * 2))
    raise RuntimeError(f"Range {start}-{end} failed for {url}")


def download_file(url: str, dest: pathlib.Path, expected_size: int | None = None, expected_sha: str | None = None) -> pathlib.Path:
    if dest.exists():
        if (expected_size is None or dest.stat().st_size == expected_size) and (
            expected_sha is None or sha256_file(dest) == expected_sha
        ):
            return dest
    size = expected_size if expected_size is not None else probe_size(url)
    if size <= CHUNK_SIZE:
        part = dest.with_suffix(dest.suffix + ".part")
        for attempt in range(1, 8):
            cmd = [
                "curl", "-q", "-fLsS",
                *PROXY_ARGS,
                "--connect-timeout", "15", "--max-time", "600",
                "--continue-at", "-",
                "-o", str(part), url,
            ]
            res = subprocess.run(cmd, env=CLEAN_ENV, capture_output=True, text=True)
            if res.returncode == 0 and part.stat().st_size == size:
                if expected_sha and sha256_file(part) != expected_sha:
                    part.unlink(missing_ok=True)
                    continue
                part.replace(dest)
                return dest
            time.sleep(min(15, attempt * 2))
        raise RuntimeError(f"Download failed for {url}")

    # Multi-range download for large files (>16 MiB)
    pdir = PARTS_DIR / dest.name
    pdir.mkdir(parents=True, exist_ok=True)
    n_chunks = (size + CHUNK_SIZE - 1) // CHUNK_SIZE
    ranges = [(i, i * CHUNK_SIZE, min(size, (i + 1) * CHUNK_SIZE) - 1) for i in range(n_chunks)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(fetch_range, url, s, e, pdir / f"{i:04d}.part") for i, s, e in ranges]
        for f in concurrent.futures.as_completed(futs):
            f.result()
    assembled = dest.with_suffix(dest.suffix + ".assembled")
    h = hashlib.sha256()
    with assembled.open("wb") as out:
        for i, _, _ in ranges:
            data = (pdir / f"{i:04d}.part").read_bytes()
            h.update(data)
            out.write(data)
    if assembled.stat().st_size != size:
        assembled.unlink(missing_ok=True)
        raise RuntimeError(f"Assembled size mismatch for {dest.name}")
    if expected_sha and h.hexdigest() != expected_sha:
        assembled.unlink(missing_ok=True)
        raise RuntimeError(f"Assembled SHA256 mismatch for {dest.name}")
    assembled.replace(dest)
    for i, _, _ in ranges:
        (pdir / f"{i:04d}.part").unlink(missing_ok=True)
    return dest


def parse_packages() -> dict[str, dict[str, str]]:
    txt = PKG_INDEX.read_text()
    pkgs: dict[str, dict[str, str]] = {}
    for block in txt.strip().split("\n\n"):
        d: dict[str, str] = {}
        for line in block.splitlines():
            if ": " in line:
                k, v = line.split(": ", 1)
                d[k] = v
        if d.get("Version") == TARGET_VERSION:
            pkgs[d["Package"]] = d
    return pkgs


def resolve_closure(pkgs: dict[str, dict[str, str]]) -> list[dict[str, str]]:
    seen: set[str] = set()
    queue = list(ROOT_PACKAGES)
    while queue:
        p = queue.pop(0)
        if p in seen or p not in pkgs:
            continue
        seen.add(p)
        for dep in pkgs[p].get("Depends", "").split(","):
            dep = dep.strip()
            if not dep:
                continue
            dn = dep.split()[0]
            if dn in pkgs and dn not in seen:
                queue.append(dn)
    return [pkgs[p] for p in sorted(seen)]


def fix_symlinks(prefix: pathlib.Path) -> int:
    fixed = 0
    for p in prefix.rglob("*"):
        if p.is_symlink():
            target = os.readlink(p)
            if target.startswith("/"):
                private = prefix / target.lstrip("/")
                if private.exists() or private.is_symlink():
                    p.unlink()
                    p.symlink_to(os.path.relpath(private, p.parent))
                    fixed += 1
    return fixed


def main() -> None:
    DEB_DIR.mkdir(parents=True, exist_ok=True)
    ROCM_PREFIX.mkdir(parents=True, exist_ok=True)
    WHEEL_DIR.mkdir(parents=True, exist_ok=True)
    PARTS_DIR.mkdir(parents=True, exist_ok=True)

    pkgs = parse_packages()
    closure = resolve_closure(pkgs)
    total_mb = sum(int(x["Size"]) for x in closure) / 1e6
    print(f"[setup] ROCm 10.1 focused closure: {len(closure)} packages ({total_mb:.1f} MB)", flush=True)

    t0 = time.monotonic()
    deb_paths: list[pathlib.Path] = []
    # Download small debs concurrently, large files via multi-range
    small = [m for m in closure if int(m["Size"]) <= CHUNK_SIZE]
    large = [m for m in closure if int(m["Size"]) > CHUNK_SIZE]

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = {
            ex.submit(
                download_file,
                APT_BASE + m["Filename"],
                DEB_DIR / pathlib.PurePosixPath(m["Filename"]).name,
                int(m["Size"]),
                m["SHA256"],
            ): m
            for m in small
        }
        for f in concurrent.futures.as_completed(futs):
            m = futs[f]
            deb_paths.append(f.result())
            print(f"[deb] ok {m['Package']} ({int(m['Size'])/1e6:.1f} MB)", flush=True)

    for m in large:
        p = download_file(
            APT_BASE + m["Filename"],
            DEB_DIR / pathlib.PurePosixPath(m["Filename"]).name,
            int(m["Size"]),
            m["SHA256"],
        )
        deb_paths.append(p)
        print(f"[deb] ok {m['Package']} ({int(m['Size'])/1e6:.1f} MB)", flush=True)

    for w in WHEELS:
        p = download_file(WHL_BASE + w, WHEEL_DIR / w)
        with zipfile.ZipFile(p) as zf:
            bad = zf.testzip()
            if bad:
                p.unlink(missing_ok=True)
                raise RuntimeError(f"Corrupt wheel {w}: {bad}")
        print(f"[whl] ok {w} ({p.stat().st_size/1e6:.1f} MB)", flush=True)

    print(f"[setup] Downloads finished in {time.monotonic() - t0:.1f}s. Unpacking...", flush=True)
    for p in sorted(deb_paths):
        subprocess.run(["dpkg-deb", "-x", str(p), str(ROCM_PREFIX)], check=True)
    n_fixed = fix_symlinks(ROCM_PREFIX)
    print(f"[setup] Unpacked {len(deb_paths)} debs into {ROCM_PREFIX} (rewrote {n_fixed} symlinks)", flush=True)
    (BASE / "rocm10.1-ready.json").write_text(
        json.dumps(
            {
                "version": TARGET_VERSION,
                "prefix": str(ROCM_PREFIX),
                "packages": [m["Package"] for m in closure],
                "wheels": [str(WHEEL_DIR / w) for w in WHEELS],
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
