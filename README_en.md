# krea2-mi50

[中文说明](README.md) · by [@hudiniiii](https://x.com/hudiniiii)

Native AMD `gfx906` HIP kernels and launcher scripts for running `Krea 2` (`INT8 ConvRot` Hadamard rotation quantization, 1024×1024 T2I, style LoRAs, and StyleRef) on a single 16GB AMD Instinct MI50 (`gfx906`, Vega 20) Linux host with zero ComfyUI source modifications (no prebuilt ROCm packages or model weights included).

---

## 1. Benchmarks (MI50 16GB, `Krea 2 Turbo INT8 ConvRot`, 8 Steps)

MI50 16GB provides 1,024 GB/s theoretical HBM2 bandwidth, native `v_dot4_i32_i8` (`sdot4`), and `v_dot2_f32_f16` (`fdot2`), with no matrix cores (no MFMA / FP8 / FP4) and fixed Wave64 execution. Running ComfyUI's `Krea 2` INT8 ConvRot weights on `gfx906` hits three main bottlenecks:

1. `hipBLASLt` (`torch._int_mm`) is unavailable on `gfx906`, leaving `rocBLAS` INT8 or dequantized fallbacks ~4x slower;
2. PyTorch Math SDPA takes 8.95 GB VRAM at 1024×1024 T2I (`L=4,352`) and OOMs at 33 GB under StyleRef (`L=8,448`);
3. Qwen Image VAE uses `D=384` attention in its mid-block, which also OOMs on 16GB cards when materialized.

`launch_comfyui.py` registers a high-priority `"gfx906"` `comfy_kitchen` backend and hooks `F.scaled_dot_product_attention` via `sys.meta_path` right after `comfy_kitchen` imports (enabling `--use-pytorch-cross-attention` by default), leaving ComfyUI's source tree untouched. Measured baselines on MI50 16GB (Intel Core i5-13400F + 64GB DDR5, ComfyUI `v0.46.0`, private ROCm 10.1 `gfx906`, PyTorch `2.14.1+gfx906`):

| Task (8 Steps, all weights in VRAM, no CPU offload) | Resolution | Step Time | End-to-End | Peak Temp |
| :--- | :---: | :---: | :---: | :---: |
| T2I (cold start) | 1024×1024 | 5.42 s/it | 54.2 s | 52 °C |
| T2I (warm) | 1024×1024 | 5.41 s/it | 46.1 s | 65 °C |
| T2I + `krea2_darkbrush` LoRA | 768×1024 | 3.86 s/it | 44.1 s | 53 °C |
| StyleRef + `krea2_style_reference` LoRA | 1024×1024 | 13.8 s/it | 115.2 s | 60 °C |

---

## 2. Native `gfx906` HIP Kernels (`gfx906_ops/libkrea2_gfx906_ops.so`)

1. **Wave64 Zero-LDS Radix-4 Hadamard + Rowwise INT8 Quantization** (`gfx906_ops.hip`): supports `G ∈ {16, 64, 256}`, performing 256-point orthogonal rotation in registers using 9 `__shfl_xor` instructions; the underlying HIP kernel supports fused `RMSNorm / Modulation / SiLU / GELU` with rowwise INT8 quantization (`comfy_kitchen` dispatch wires `RMSNorm / Modulation / gelu_tanh`).
2. **128×128×32 `v_dot4_i32_i8` Fused INT8 GEMM** (`gfx906_ops.hip`): bypasses `hipBLASLt` at 100 VGPRs / 0 spills / 2 waves/SIMD, reaching **35.89 TOPS** standalone and **29.0–30.1 TOPS** end-to-end with ConvRot rotation/quantization, with no intermediate int32 buffer.
3. **Wave64 `sdot4` 1D-Grid GEMV** (`gfx906_ops.hip`): covers small `M`, non-32-aligned `K` (such as text projection layer `txtfusion.projector` `K=12, M>65535` on long prompts), and irregular shapes.
4. **Dual-Path (FP16 / FP32) Wave64 FlashAttention-2** (`gfx906_flash_attn.hip`, `D <= 128`, O(L) memory, no `L²` score matrix):
   - `FP16` uses a 28 KiB LDS Wave64 `fdot2` kernel (`Br=64, Bc=32`, 96 VGPRs / 0 spills / 2 waves/SIMD): **57 ms (8.1 TFLOPS) / 0.59 GB VRAM** at `L=4,352`, and **216 ms (8.1 TFLOPS) / 0.77 GB VRAM** at StyleRef `L=8,448`.
   - `BF16` / `FP32` uses a 21.1 KiB LDS pure FP32 `fmaf` path (`Br=32, Bc=32`, **3.16 TFLOPS**, `< 1e-6` FP32 error) to preserve BF16 dynamic range without FP16 overflow.
   - Supports GQA, `causal`, broadcast `bool/f32/f16/bf16` masks, `L_q=1` KV-cache decode, and all-masked row NaN guards; non-4D or grad-enabled calls fall back cleanly to PyTorch SDPA.
5. **Large-Head (`D > 128`) Q-Chunked SDPA** (`comfy_kitchen_gfx906.py`): dynamically bounds per-chunk score memory by `B * H_q * L_kv` to handle Qwen Image VAE's `(1, 1, L, 384)` attention (2.72 GB VRAM at 1024×1024, no OOM at 1536×1536).

---

## 3. Layout, Build & Usage

```text
krea2-mi50/
├── gfx906_ops/
│   ├── gfx906_ops.hip              # Wave64 Hadamard / INT8 GEMM / GEMV
│   ├── gfx906_flash_attn.hip       # Wave64 FP16 fdot2 + FP32 FA2
│   ├── build.py                    # Builds libkrea2_gfx906_ops.so via ROCm clang++
│   ├── ops_runtime.py              # ctypes bindings and runtime dispatch
│   ├── comfy_kitchen_gfx906.py     # comfy_kitchen "gfx906" backend & SDPA hook
│   ├── test_gfx906_ops.py          # Kernel accuracy, edge-case & perf tests
│   └── test_comfy_integration.py   # ComfyUI Krea 2 integration regression tests
├── launch_comfyui.py               # Zero-edit post-import hook launcher
├── krea2-local                     # Service control, thermal status & CLI
├── krea2_client.py                 # Dependency-free stdlib ComfyUI HTTP client
├── download_krea2_models.py        # Multi-range SHA256 downloader for Comfy-Org/Krea-2
└── setup_rocm_and_torch.py         # Private ROCm 10.1 gfx906 + PyTorch installer
```

### Prerequisites & Environment Variables

Requires a `gfx906`-capable ROCm toolchain (`$ROCM_PATH/llvm/bin/clang++` and `libamdhip64.so`), a matching PyTorch Python environment, ComfyUI (`>= v0.46.0`), and `Comfy-Org/Krea-2` weights (`download_krea2_models.py` accepts specific filenames for selective downloads).

All scripts resolve paths via environment variables (default root `/data/krea2-local`; override to match your machine):
- `KREA2_DATA_DIR`: default root directory for ROCm, venv, ComfyUI, and models
- `ROCM_PATH`: ROCm toolchain root (e.g. `/opt/rocm` or `$KREA2_DATA_DIR/rocm10.1/opt/rocm/core-10.1`)
- `KREA2_VENV_PY`: Python interpreter with PyTorch installed (default `$KREA2_DATA_DIR/venv/bin/python`)
- `KREA2_COMFY_DIR`: ComfyUI checkout directory (default `$KREA2_DATA_DIR/ComfyUI`)
- `KREA2_PROXY`: optional HTTP/HTTPS proxy for downloads (falls back to `HTTPS_PROXY`/`HTTP_PROXY`)

*Note: launch via `./krea2-local up` so ROCm library paths are injected automatically; sysfs thermal/fan telemetry in `krea2-local` defaults to PCI `0000:03:00.0` and `nct6687` and can be adjusted per board.*

### Build & Run

```bash
# 1. Build the native HIP kernel library
python3 gfx906_ops/build.py

# 2. Run kernel & ComfyUI integration tests
./krea2-local test

# 3. Start / check / stop the ComfyUI server (default http://127.0.0.1:8188)
./krea2-local up
./krea2-local status
./krea2-local down

# 4. 1024x1024 text-to-image
./krea2-local gen \
  --prompt "A quiet mountain shrine in autumn rain, warm lantern light, storybook illustration" \
  --width 1024 --height 1024 --steps 8 --seed 42 \
  --out /tmp/out.png

# 5. StyleRef transfer (up to 3 --style-ref images; can chain with --lora)
./krea2-local gen \
  --prompt "A traveler holding a glowing lantern on a misty stone bridge" \
  --style-ref /path/to/style_ref.png --style-strength 0.76 \
  --width 1024 --height 1024 --out /tmp/styleref.png
```

---

## Related `gfx906` Projects

- [SensuiProductions/qwen4-35b-a3b-mi50](https://github.com/SensuiProductions/qwen4-35b-a3b-mi50) — Qwen4-35B-A3B local inference and 120W power-cap setup on 16GB MI50
- [Comfy-Org/ComfyUI](https://github.com/Comfy-Org/ComfyUI) — upstream workflow engine and Krea 2 support
- [LaoBro/ComfyUI-GPU-Tuning](https://github.com/LaoBro/ComfyUI-GPU-Tuning) — runtime ComfyUI tuning and `128×64` HIP attention reference for `gfx906` / RDNA2
- [nlzy/vllm-gfx906](https://github.com/nlzy/vllm-gfx906) & [mixa3607/ML-gfx906](https://github.com/mixa3607/ML-gfx906) — community ROCm and PyTorch builds for Vega 20

## License

MIT License.
