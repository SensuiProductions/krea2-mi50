#!/usr/bin/env python3
"""Krea 2 ComfyUI HTTP client (T2I + StyleRef + LoRA) with local-proxy bypass."""
from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import random
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

DEFAULT_URL = os.environ.get("KREA2_URL", "http://127.0.0.1:8188")
DEFAULT_UNET = "krea2_turbo_int8_convrot.safetensors"
DEFAULT_CLIP = "qwen3vl_4b_int8_convrot.safetensors"
DEFAULT_VAE = "qwen_image_vae.safetensors"
DEFAULT_STYLEREF_LORA = "krea2_style_reference.safetensors"
DEFAULT_ENHANCE_SYSTEM_PROMPT = (
    "You are an expert prompt engineer for text-to-image models. "
    "Expand the user's short prompt into a vivid, coherent, detailed image-generation prompt "
    "describing subject, composition, lighting, colors, textures, and atmosphere in 2-4 sentences. "
    "Output only the expanded prompt."
)


def _opener() -> urllib.request.OpenerDirector:
    # Always bypass local HTTP/SOCKS proxies when talking to local ComfyUI
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def get_system_stats(base_url: str = DEFAULT_URL, timeout: float = 5.0) -> dict | None:
    try:
        with _opener().open(f"{base_url.rstrip('/')}/system_stats", timeout=timeout) as r:
            if r.status == 200:
                return json.loads(r.read().decode("utf-8"))
    except Exception:
        return None
    return None


def upload_image(image_path: str | Path, base_url: str = DEFAULT_URL, overwrite: bool = True) -> str:
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Style reference image not found: {path}")
    data = path.read_bytes()
    # Content-addressed prefix prevents collisions when multiple style refs share the same basename
    digest = hashlib.sha256(data).hexdigest()[:10]
    upload_name = f"krea2_{digest}_{path.name}"
    boundary = f"----Krea2Boundary{uuid.uuid4().hex}"
    ctype = mimetypes.guess_type(str(path))[0] or "image/png"
    body = b"".join([
        f"--{boundary}\r\n".encode(),
        f'Content-Disposition: form-data; name="image"; filename="{upload_name}"\r\n'.encode(),
        f"Content-Type: {ctype}\r\n\r\n".encode(),
        data,
        b"\r\n",
        f"--{boundary}\r\n".encode(),
        b'Content-Disposition: form-data; name="overwrite"\r\n\r\n',
        (b"true" if overwrite else b"false"),
        b"\r\n",
        f"--{boundary}--\r\n".encode(),
    ])
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/upload/image",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with _opener().open(req, timeout=60) as r:
        resp = json.loads(r.read().decode("utf-8"))
    return resp["name"]


def _attach_prompt_enhancer(graph: dict, prompt: str, clip_ref: list, seed: int, max_length: int = 256) -> list:
    graph["16"] = {
        "class_type": "TextGenerateV2",
        "inputs": {
            "clip": clip_ref,
            "prompt": prompt,
            "max_length": int(max_length),
            "sampling_mode": "on",
            "sampling_mode.temperature": 0.7,
            "sampling_mode.top_k": 64,
            "sampling_mode.top_p": 0.95,
            "sampling_mode.min_p": 0.05,
            "sampling_mode.repetition_penalty": 1.05,
            "sampling_mode.presence_penalty": 0.0,
            "sampling_mode.seed": int(seed),
            "thinking": False,
            "use_default_template": True,
            "mtp": "auto",
            "system_prompt": DEFAULT_ENHANCE_SYSTEM_PROMPT,
        },
    }
    return ["16", 0]


def build_t2i_graph(
    prompt: str,
    *,
    width: int = 1024,
    height: int = 1024,
    steps: int = 8,
    cfg: float = 1.0,
    seed: int | None = None,
    sampler_name: str = "euler",
    scheduler: str = "simple",
    unet_name: str = DEFAULT_UNET,
    clip_name: str = DEFAULT_CLIP,
    vae_name: str = DEFAULT_VAE,
    lora_name: str | None = None,
    lora_strength: float = 0.8,
    negative_prompt: str | None = None,
    enhance_prompt: bool = False,
    filename_prefix: str = "krea2_local_t2i",
) -> dict:
    if seed is None:
        seed = random.randint(1, 2**53 - 1)
    graph: dict = {
        "10": {"class_type": "UNETLoader", "inputs": {"unet_name": unet_name, "weight_dtype": "default"}},
        "11": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip_name, "type": "krea2", "device": "default"}},
        "12": {"class_type": "VAELoader", "inputs": {"vae_name": vae_name}},
        "5": {"class_type": "EmptySD3LatentImage", "inputs": {"width": int(width), "height": int(height), "batch_size": 1}},
    }
    prompt_val: str | list = _attach_prompt_enhancer(graph, prompt, ["11", 0], seed) if enhance_prompt else prompt
    graph["6"] = {"class_type": "CLIPTextEncode", "inputs": {"text": prompt_val, "clip": ["11", 0]}}
    neg_text = negative_prompt.strip() if negative_prompt else ""
    if neg_text:
        graph["13"] = {"class_type": "CLIPTextEncode", "inputs": {"text": neg_text, "clip": ["11", 0]}}
    else:
        graph["13"] = {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["6", 0]}}

    model_ref = ["10", 0]
    if lora_name:
        graph["15"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": model_ref,
                "lora_name": lora_name,
                "strength_model": float(lora_strength),
            },
        }
        model_ref = ["15", 0]

    graph["3"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": model_ref,
            "positive": ["6", 0],
            "negative": ["13", 0],
            "latent_image": ["5", 0],
            "seed": int(seed),
            "steps": int(steps),
            "cfg": float(cfg),
            "sampler_name": sampler_name,
            "scheduler": scheduler,
            "denoise": 1.0,
        },
    }
    graph["8"] = {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["12", 0]}}
    graph["29"] = {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": filename_prefix}}
    return graph


def build_styleref_graph(
    prompt: str,
    style_image_name: str,
    *,
    style_image_name2: str | None = None,
    style_image_name3: str | None = None,
    width: int = 1024,
    height: int = 1024,
    steps: int = 8,
    cfg: float = 1.0,
    seed: int | None = None,
    sampler_name: str = "euler",
    scheduler: str = "simple",
    style_strength: float = 0.76,
    unet_name: str = DEFAULT_UNET,
    clip_name: str = DEFAULT_CLIP,
    vae_name: str = DEFAULT_VAE,
    lora_name: str = DEFAULT_STYLEREF_LORA,
    extra_lora_name: str | None = None,
    extra_lora_strength: float = 0.8,
    negative_prompt: str | None = None,
    enhance_prompt: bool = False,
    filename_prefix: str = "krea2_local_styleref",
) -> dict:
    if seed is None:
        seed = random.randint(1, 2**53 - 1)
    graph: dict = {
        "10": {"class_type": "UNETLoader", "inputs": {"unet_name": unet_name, "weight_dtype": "default"}},
        "11": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip_name, "type": "krea2", "device": "default"}},
        "12": {"class_type": "VAELoader", "inputs": {"vae_name": vae_name}},
        "15": {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": ["10", 0],
                "lora_name": lora_name,
                "strength_model": float(style_strength),
            },
        },
        "40": {"class_type": "LoadImage", "inputs": {"image": style_image_name}},
    }
    model_ref = ["15", 0]
    if extra_lora_name and extra_lora_name != lora_name:
        graph["17"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": model_ref,
                "lora_name": extra_lora_name,
                "strength_model": float(extra_lora_strength),
            },
        }
        model_ref = ["17", 0]
    graph["64"] = {
        "class_type": "ModelSamplingFlux",
        "inputs": {
            "model": model_ref,
            "max_shift": 1.15,
            "base_shift": 0.5,
            "width": int(width),
            "height": int(height),
        },
    }
    prompt_val: str | list = _attach_prompt_enhancer(graph, prompt, ["11", 0], seed) if enhance_prompt else prompt
    te_inputs: dict = {
        "clip": ["11", 0],
        "prompt": prompt_val,
        "vae": ["12", 0],
        "image1": ["40", 0],
    }
    if style_image_name2:
        graph["41"] = {"class_type": "LoadImage", "inputs": {"image": style_image_name2}}
        te_inputs["image2"] = ["41", 0]
    if style_image_name3:
        graph["42"] = {"class_type": "LoadImage", "inputs": {"image": style_image_name3}}
        te_inputs["image3"] = ["42", 0]

    graph["52"] = {"class_type": "TextEncodeQwenImageEditPlus", "inputs": te_inputs}
    graph["53"] = {
        "class_type": "FluxKontextMultiReferenceLatentMethod",
        "inputs": {
            "conditioning": ["52", 0],
            "reference_latents_method": "index_timestep_zero",
        },
    }
    neg_text = negative_prompt.strip() if negative_prompt else ""
    if neg_text:
        graph["13"] = {"class_type": "CLIPTextEncode", "inputs": {"text": neg_text, "clip": ["11", 0]}}
    else:
        graph["13"] = {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["53", 0]}}
    graph["57"] = {
        "class_type": "CFGGuider",
        "inputs": {
            "model": ["64", 0],
            "positive": ["53", 0],
            "negative": ["13", 0],
            "cfg": float(cfg),
        },
    }
    graph["59"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": sampler_name}}
    graph["60"] = {
        "class_type": "BasicScheduler",
        "inputs": {
            "model": ["64", 0],
            "scheduler": scheduler,
            "steps": int(steps),
            "denoise": 1.0,
        },
    }
    graph["61"] = {
        "class_type": "EmptySD3LatentImage",
        "inputs": {"width": int(width), "height": int(height), "batch_size": 1},
    }
    graph["63"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}}
    graph["58"] = {
        "class_type": "SamplerCustomAdvanced",
        "inputs": {
            "noise": ["63", 0],
            "guider": ["57", 0],
            "sampler": ["59", 0],
            "sigmas": ["60", 0],
            "latent_image": ["61", 0],
        },
    }
    graph["62"] = {"class_type": "VAEDecode", "inputs": {"samples": ["58", 0], "vae": ["12", 0]}}
    graph["29"] = {"class_type": "SaveImage", "inputs": {"images": ["62", 0], "filename_prefix": filename_prefix}}
    return graph


def submit_and_download(
    graph: dict,
    out_path: str | Path,
    *,
    base_url: str = DEFAULT_URL,
    timeout: float = 600.0,
) -> tuple[Path, dict]:
    op = _opener()
    client_id = uuid.uuid4().hex
    payload = json.dumps({"prompt": graph, "client_id": client_id}).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/prompt",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with op.open(req, timeout=30) as r:
            resp = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"ComfyUI /prompt rejected ({e.code}): {detail}") from None

    prompt_id = resp["prompt_id"]
    t0 = time.monotonic()
    history_item = None
    consecutive_errors = 0
    while time.monotonic() - t0 < timeout:
        try:
            with op.open(f"{base_url.rstrip('/')}/history/{prompt_id}", timeout=15) as r:
                hist = json.loads(r.read().decode("utf-8"))
            consecutive_errors = 0
        except Exception as exc:
            consecutive_errors += 1
            if consecutive_errors >= 5:
                raise RuntimeError(f"Lost connection polling ComfyUI /history/{prompt_id}: {exc}") from exc
            time.sleep(1.0)
            continue
        if prompt_id in hist:
            history_item = hist[prompt_id]
            status = history_item.get("status", {})
            if status.get("status_str") == "error":
                raise RuntimeError(f"ComfyUI execution failed: {json.dumps(status, indent=2)}")
            if history_item.get("outputs"):
                break
        time.sleep(0.5)

    if not history_item or not history_item.get("outputs"):
        raise TimeoutError(f"Timed out waiting for ComfyUI prompt {prompt_id} after {timeout}s")

    image_info = None
    for node_out in history_item["outputs"].values():
        imgs = node_out.get("images") or []
        if imgs:
            image_info = imgs[0]
            break
    if not image_info:
        raise RuntimeError(f"No output images in ComfyUI history for {prompt_id}")

    qs = urllib.parse.urlencode({
        "filename": image_info["filename"],
        "subfolder": image_info.get("subfolder", ""),
        "type": image_info.get("type", "output"),
    })
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with op.open(f"{base_url.rstrip('/')}/view?{qs}", timeout=60) as r:
        out_file.write_bytes(r.read())

    elapsed = time.monotonic() - t0
    return out_file, {"prompt_id": prompt_id, "elapsed_s": round(elapsed, 2), "image": image_info}
