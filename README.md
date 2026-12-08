# krea2-mi50

[English](README_en.md) · by [@hudiniiii](https://x.com/hudiniiii)

在单张 16GB AMD Instinct MI50（`gfx906`，Vega 20）Linux 主机上，不修改 ComfyUI 源码运行 `Krea 2`（`INT8 ConvRot` Hadamard 旋转量化，1024×1024 T2I、风格 LoRA 与 StyleRef）的原生 `gfx906` HIP 算子库与管理脚本（不含预编译 ROCm 包或模型权重）。

---

## 1. 实测性能（MI50 16GB，`Krea 2 Turbo INT8 ConvRot`，8 Steps）

MI50 16GB 具备 1,024 GB/s HBM2 理论带宽、原生 `v_dot4_i32_i8`（`sdot4`）与 `v_dot2_f32_f16`（`fdot2`），无硬件矩阵核（无 MFMA / FP8 / FP4），固定 Wave64 执行。在 `gfx906` 上跑 ComfyUI 的 `Krea 2` INT8 ConvRot 权重主要会撞上三道墙：

1. `hipBLASLt`（`torch._int_mm`）在 `gfx906` 上不可用，走 `rocBLAS` INT8 或反量化回落慢约 4×；
2. PyTorch 原生 Math SDPA 在 1024×1024 T2I（`L=4,352`）占 8.95 GB 显存，在 StyleRef（`L=8,448`）下直接 33 GB OOM；
3. Qwen Image VAE 中层存在 `D=384` 大头维注意力，直接展开也会在 16GB 显存上 OOM。

`launch_comfyui.py` 通过 `sys.meta_path` 在 `comfy_kitchen` 导入后注册高优先级 `"gfx906"` 后端并接管 `F.scaled_dot_product_attention`（默认启用 `--use-pytorch-cross-attention`），不改动 ComfyUI 源码。以下为本机 16GB MI50 实测基线（Intel Core i5-13400F + 64GB DDR5、ComfyUI `v0.46.0`、私有 ROCm 10.1 `gfx906`、PyTorch `2.14.1+gfx906`）：

| 任务（8 Steps，全显存常驻，无 CPU 卸载） | 分辨率 | 实测步速 | 端到端耗时 | 峰值温度 |
| :--- | :---: | :---: | :---: | :---: |
| T2I（冷启动） | 1024×1024 | 5.42 s/it | 54.2 s | 52 °C |
| T2I（热运行） | 1024×1024 | 5.41 s/it | 46.1 s | 65 °C |
| T2I + `krea2_darkbrush` LoRA | 768×1024 | 3.86 s/it | 44.1 s | 53 °C |
| StyleRef + `krea2_style_reference` LoRA | 1024×1024 | 13.8 s/it | 115.2 s | 60 °C |

---

## 2. 原生 `gfx906` HIP 算子（`gfx906_ops/libkrea2_gfx906_ops.so`）

1. **Wave64 零共享内存（0-LDS）Radix-4 Hadamard + Rowwise INT8 量化**（`gfx906_ops.hip`）：支持 `G ∈ {16, 64, 256}`，纯寄存器 9 条 `__shfl_xor` 完成 256 点正交旋转；底层 HIP kernel 支持融合 `RMSNorm / Modulation / SiLU / GELU` 与行级 INT8 量化（`comfy_kitchen` 接入层已启用 `RMSNorm / Modulation / gelu_tanh`）。
2. **128×128×32 `v_dot4_i32_i8` 融合 INT8 GEMM**（`gfx906_ops.hip`）：绕开 `hipBLASLt`，100 VGPR / 0 spill / 2 waves/SIMD，单核 **35.89 TOPS**，端到端含 ConvRot 旋转量化 **29.0–30.1 TOPS**，零中间 int32 缓冲区。
3. **Wave64 `sdot4` 1D-Grid GEMV**（`gfx906_ops.hip`）：覆盖小 `M`、非 32 对齐 `K`（如文本投影层 `txtfusion.projector` `K=12, M>65535` 长 prompt）等奇异维度。
4. **FP16 / FP32 双路径 Wave64 FlashAttention-2**（`gfx906_flash_attn.hip`，`D <= 128`，O(L) 显存、免 `L²` 得分矩阵）：
   - `FP16` 走 28 KiB LDS Wave64 `fdot2`（`Br=64, Bc=32`，96 VGPR / 0 spill / 2 waves/SIMD）：`L=4,352` 仅 **57 ms（8.1 TFLOPS）/ 0.59 GB VRAM**；StyleRef `L=8,448` 仅 **216 ms（8.1 TFLOPS）/ 0.77 GB VRAM**。
   - `BF16` / `FP32` 走 21.1 KiB LDS 纯 FP32 `fmaf` 路径（`Br=32, Bc=32`，实测 **3.16 TFLOPS**，FP32 误差 `< 1e-6`，避免 BF16 转 FP16 溢出）。
   - 支持 GQA、`causal`、广播 `bool/f32/f16/bf16` mask、`L_q=1` 增量解码与全屏蔽行防 NaN；含梯度或非 4D 调用回落 PyTorch 原生 SDPA。
5. **大头维（`D > 128`）动态分块 Q-Chunked SDPA**（`comfy_kitchen_gfx906.py`）：按 `B * H_q * L_kv` 动态限制单块得分显存，接管 Qwen Image VAE 的 `(1, 1, L, 384)` 注意力，1024×1024 显存 2.72 GB，1536×1536 不 OOM。

---

## 3. 目录、编译与用法

```text
krea2-mi50/
├── gfx906_ops/
│   ├── gfx906_ops.hip              # Wave64 Hadamard / INT8 GEMM / GEMV
│   ├── gfx906_flash_attn.hip       # Wave64 FP16 fdot2 + FP32 FA2
│   ├── build.py                    # 使用 ROCm clang++ 编译 libkrea2_gfx906_ops.so
│   ├── ops_runtime.py              # ctypes 绑定与运行时调度
│   ├── comfy_kitchen_gfx906.py     # comfy_kitchen "gfx906" 后端与 SDPA hook
│   ├── test_gfx906_ops.py          # 算子精度、边界与性能测试
│   └── test_comfy_integration.py   # ComfyUI Krea 2 集成回归测试
├── launch_comfyui.py               # 零侵入 post-import hook 启动器
├── krea2-local                     # 服务启停、温控状态与出图 CLI
├── krea2_client.py                 # 零依赖标准库 ComfyUI HTTP 客户端
├── download_krea2_models.py        # Comfy-Org/Krea-2 分块校验下载脚本
└── setup_rocm_and_torch.py         # 私有 ROCm 10.1 gfx906 + PyTorch 解压安装脚本
```

### 前置准备与环境变量

运行前需准备好支持 `gfx906` 的 ROCm 工具链（含 `$ROCM_PATH/llvm/bin/clang++` 与 `libamdhip64.so`）、对应 PyTorch Python 环境、ComfyUI（`>= v0.46.0`）以及 `Comfy-Org/Krea-2` 权重（`download_krea2_models.py` 支持传入具体文件名按需下载）。

所有脚本通过环境变量定位目录（默认根路径 `/data/krea2-local`，按本机实际路径覆盖）：
- `KREA2_DATA_DIR`：ROCm、venv、ComfyUI 与模型的默认总目录
- `ROCM_PATH`：ROCm 工具链目录（如 `/opt/rocm` 或 `$KREA2_DATA_DIR/rocm10.1/opt/rocm/core-10.1`）
- `KREA2_VENV_PY`：含 PyTorch 的 Python 解释器路径（默认 `$KREA2_DATA_DIR/venv/bin/python`）
- `KREA2_COMFY_DIR`：ComfyUI 目录（默认 `$KREA2_DATA_DIR/ComfyUI`）
- `KREA2_PROXY`：可选 HTTP/HTTPS 下载代理（未设置时读取 `HTTPS_PROXY`/`HTTP_PROXY`）

*注：建议使用 `./krea2-local up` 启动以自动注入 ROCm 运行时路径；`krea2-local` 内的 sysfs 温控/风扇读取默认针对 PCI `0000:03:00.0` 与 `nct6687`，其他主板可按需修改。*

### 编译与运行

```bash
# 1. 编译原生 HIP 算子库
python3 gfx906_ops/build.py

# 2. 运行算子与 ComfyUI 集成回归测试
./krea2-local test

# 3. 启动 / 查看状态 / 停止 ComfyUI 服务（默认 http://127.0.0.1:8188）
./krea2-local up
./krea2-local status
./krea2-local down

# 4. 1024x1024 文生图
./krea2-local gen \
  --prompt "A quiet mountain shrine in autumn rain, warm lantern light, storybook illustration" \
  --width 1024 --height 1024 --steps 8 --seed 42 \
  --out /tmp/out.png

# 5. StyleRef 参考图画风迁移（最多支持 3 张 --style-ref，可叠加 --lora）
./krea2-local gen \
  --prompt "A traveler holding a glowing lantern on a misty stone bridge" \
  --style-ref /path/to/style_ref.png --style-strength 0.76 \
  --width 1024 --height 1024 --out /tmp/styleref.png
```

---

## 相关 `gfx906` 项目

- [SensuiProductions/qwen4-35b-a3b-mi50](https://github.com/SensuiProductions/qwen4-35b-a3b-mi50) — 16GB MI50 上的 Qwen4-35B-A3B 本地推理与 120W 限功配置
- [Comfy-Org/ComfyUI](https://github.com/Comfy-Org/ComfyUI) — 上游工作流引擎与 Krea 2 支持
- [LaoBro/ComfyUI-GPU-Tuning](https://github.com/LaoBro/ComfyUI-GPU-Tuning) — 面向 `gfx906` / RDNA2 的 ComfyUI 运行时调优与 `128×64` HIP 注意力参考
- [nlzy/vllm-gfx906](https://github.com/nlzy/vllm-gfx906) 与 [mixa3607/ML-gfx906](https://github.com/mixa3607/ML-gfx906) — Vega 20 社区维护的 ROCm 与 PyTorch 构建

## 许可

MIT License。
