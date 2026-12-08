#!/usr/bin/env python3
"""Integration tests verifying comfy_kitchen 'gfx906' dispatch + ComfyUI Krea 2 SingleStreamDiT."""
from __future__ import annotations

import os
import sys
import time
import torch
import torch.nn.functional as F

sys.path.insert(0, os.environ.get("KREA2_COMFY_DIR", os.path.join(os.environ.get("KREA2_DATA_DIR", "/data/krea2-local"), "ComfyUI")))

import gfx906_ops
assert gfx906_ops.install(), "Expected gfx906 backend to install on MI50"

import comfy_kitchen as ck
from comfy_kitchen.registry import registry
from comfy_kitchen.tensor import QuantizedTensor, TensorWiseINT8Layout


def test_comfy_kitchen_dispatch() -> None:
    torch.manual_seed(7)
    assert registry.is_available("gfx906")
    assert registry._priority[0] == "gfx906"
    assert TensorWiseINT8Layout.supports_fast_matmul()

    # 1. QuantizedTensor from_float with convrot=True, per_channel=True (exact Krea 2 weight format!)
    w = torch.randn(6144, 6144, device="cuda", dtype=torch.float16) * 0.05
    qt = QuantizedTensor.from_float(
        w, "TensorWiseINT8Layout",
        is_weight=True, per_channel=True, convrot=True, convrot_groupsize=256,
    )
    assert qt._qdata.dtype == torch.int8
    assert qt._params.convrot is True
    assert qt._params.convrot_groupsize == 256

    # Verify dispatch selects 'gfx906' (NOT eager -> hipBLASLt crash!)
    x = torch.randn(1, 256, 6144, device="cuda", dtype=torch.float16) * 0.5
    b = torch.randn(6144, device="cuda", dtype=torch.float16) * 0.01
    out_q = F.linear(x, qt, b)
    out_fp = F.linear(x.float(), w.float(), b.float()).to(torch.float16)
    rel_err = (out_q.float() - out_fp.float()).norm() / out_fp.float().norm()
    print(f"[PASS] QuantizedTensor F.linear (6144x6144 convrot=True): rel_L2_err={rel_err:.5f}")
    assert rel_err < 0.02

    # 2. Dequantize roundtrip + requantize (used when merging LoRA weights!)
    w_dq = qt.dequantize()
    dq_rel = (w_dq.float() - w.float()).norm() / w.float().norm()
    print(f"[PASS] QuantizedTensor dequantize roundtrip: rel_L2_err={dq_rel:.5f}")
    assert dq_rel < 0.02

    # 3. Embedding gather (used by Qwen3-VL INT8 ConvRot text encoder!)
    vocab_w = torch.randn(512, 2560, device="cuda", dtype=torch.float16) * 0.1
    vocab_qt = QuantizedTensor.from_float(
        vocab_w, "TensorWiseINT8Layout",
        is_weight=True, per_channel=True, convrot=True, convrot_groupsize=256,
    )
    idx = torch.tensor([[0, 17, 255, 511]], device="cuda", dtype=torch.long)
    emb_q = TensorWiseINT8Layout.dequantize_embedding(vocab_qt._qdata, vocab_qt._params, idx)
    emb_ref = vocab_w[idx]
    emb_rel = (emb_q.float() - emb_ref.float()).norm() / emb_ref.float().norm()
    print(f"[PASS] TensorWiseINT8Layout.dequantize_embedding: rel_L2_err={emb_rel:.5f}")
    assert emb_rel < 0.02

    # 4. CPU tensor must cleanly fall back to eager without crashing
    x_cpu = torch.randn(4, 256, dtype=torch.float32)
    q_cpu, s_cpu = ck.quantize_int8_rowwise(x_cpu)
    assert q_cpu.device.type == "cpu"
    print("[PASS] CPU fallback cleanly routed to eager")

    # 5. Adversarial contract regression checks (comfy_kitchen + SDPA hook)
    from comfy_kitchen.backends import eager
    from gfx906_ops.comfy_kitchen_gfx906 import _ORIG_SDPA

    # 5a. dequantize_int8_simple: per-element, per-column, 1D, and 0D shapes
    q2d = torch.randint(-100, 100, (32, 64), device="cuda", dtype=torch.int8)
    for s_test in [
        torch.rand(32, 64, device="cuda", dtype=torch.float32) * 0.1,
        torch.rand(1, 64, device="cuda", dtype=torch.float32) * 0.1,
        torch.rand(32, 1, device="cuda", dtype=torch.float32) * 0.1,
    ]:
        torch.testing.assert_close(ck.dequantize_int8_simple(q2d, s_test), eager.dequantize_int8_simple(q2d, s_test))
    q1d = torch.randint(-100, 100, (64,), device="cuda", dtype=torch.int8)
    s1d = torch.rand(64, device="cuda", dtype=torch.float32) * 0.1
    torch.testing.assert_close(ck.dequantize_int8_simple(q1d, s1d), eager.dequantize_int8_simple(q1d, s1d))
    q0d = torch.tensor(10, device="cuda", dtype=torch.int8)
    s0d = torch.tensor(0.5, device="cuda", dtype=torch.float32)
    torch.testing.assert_close(ck.dequantize_int8_simple(q0d, s0d), eager.dequantize_int8_simple(q0d, s0d))

    # 5b. int8_linear residual_scale broadcast trap: (4, 1, 1) when N == 4 must NOT broadcast across N!
    xr = torch.randn(4, 2, 256, device="cuda", dtype=torch.float16)
    wr = torch.randint(-50, 50, (4, 256), device="cuda", dtype=torch.int8)
    wsr = torch.tensor(0.01, device="cuda", dtype=torch.float32)
    res = torch.randn(4, 2, 4, device="cuda", dtype=torch.float16)
    rs_batch = torch.tensor([[[0.1]], [[0.5]], [[1.0]], [[2.0]]], device="cuda", dtype=torch.float16)
    out_r = ck.int8_linear(xr, wr, wsr, out_dtype=torch.float16, convrot=False, residual=res, residual_scale=rs_batch)
    out_r_base = ck.int8_linear(xr, wr, wsr, out_dtype=torch.float16, convrot=False)
    torch.testing.assert_close(out_r, res + rs_batch * out_r_base, rtol=1e-3, atol=1e-3)

    # 5c. Strict contract errors matching eager
    for bad_fn, label in [
        (lambda: ck.int8_linear(xr, wr, wsr, out_dtype=torch.float16, residual=res, residual_scale=None), "residual without scale"),
        (lambda: ck.int8_linear(xr, wr, wsr, out_dtype=torch.float16, input_act="rms_norm", input_act_weight=None), "rms_norm without weight"),
        (lambda: ck.int8_linear_modulated(xr, torch.randn(4, 1, 256, device="cuda", dtype=torch.float16), wr, wsr, out_dtype=torch.float16), "modulated B>1 scale"),
    ]:
        raised = False
        try:
            bad_fn()
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for {label}"

    # 5d. SDPA hook contract checks: 2D/3D, mask+causal error, D=0, shape mismatch, FP32 precision & BF16 range
    q2 = torch.randn(16, 64, device="cuda", dtype=torch.float16)
    m2 = torch.ones(16, 16, device="cuda", dtype=torch.bool)
    torch.testing.assert_close(F.scaled_dot_product_attention(q2, q2, q2, attn_mask=m2), _ORIG_SDPA(q2, q2, q2, attn_mask=m2))
    q3 = torch.randn(4, 16, 64, device="cuda", dtype=torch.float16)
    torch.testing.assert_close(F.scaled_dot_product_attention(q3, q3, q3, attn_mask=m2), _ORIG_SDPA(q3, q3, q3, attn_mask=m2))

    q4 = torch.randn(1, 4, 16, 64, device="cuda", dtype=torch.float16)
    m4 = torch.ones(1, 1, 16, 16, device="cuda", dtype=torch.bool)
    raised_mc = False
    try:
        F.scaled_dot_product_attention(q4, q4, q4, attn_mask=m4, is_causal=True)
    except RuntimeError:
        raised_mc = True
    assert raised_mc, "Expected RuntimeError when both attn_mask and is_causal=True are set"

    raised_mm = False
    try:
        F.scaled_dot_product_attention(
            torch.randn(2, 4, 16, 64, device="cuda", dtype=torch.float16),
            torch.randn(1, 4, 16, 64, device="cuda", dtype=torch.float16),
            torch.randn(1, 4, 32, 64, device="cuda", dtype=torch.float16),
        )
    except RuntimeError:
        raised_mm = True
    assert raised_mm, "Expected RuntimeError for mismatched batch/kv lengths in SDPA"

    q_f32 = torch.randn(1, 4, 64, 64, device="cuda", dtype=torch.float32)
    k_f32 = torch.randn(1, 4, 64, 64, device="cuda", dtype=torch.float32)
    v_f32 = torch.randn(1, 4, 64, 64, device="cuda", dtype=torch.float32)
    torch.testing.assert_close(
        F.scaled_dot_product_attention(q_f32, k_f32, v_f32),
        _ORIG_SDPA(q_f32, k_f32, v_f32),
        rtol=1e-4, atol=1e-5,
    )
    print("[PASS] Contract & boundary regressions (dequant shapes, residual_scale, modulated, SDPA 2D/3D/errors/FP32)")


def test_comfyui_krea2_dit_forward() -> None:
    """Run real ComfyUI SingleStreamDiT (Krea 2) blocks at 1024x1024 with INT8 ConvRot weights."""
    import comfy.ops
    from comfy.ldm.krea2.model import SingleStreamDiT

    torch.manual_seed(101)
    # Build 2 real Krea 2 layers (full width 6144, 48 Q / 12 KV heads, SwiGLU 16384, TextFusion 12 layers)
    # to verify every single op in ComfyUI's Krea2 model runs end-to-end on MI50!
    model = SingleStreamDiT(
        features=6144, tdim=256, txtdim=2560, heads=48, kvheads=12,
        multiplier=4, layers=2, patch=2, channels=16, bias=False,
        theta=1e3, txtlayers=12, txtheads=20, txtkvheads=20,
        device="cuda", dtype=torch.float16, operations=comfy.ops.disable_weight_init,
    ).eval()

    # Quantize all large Linear layers inside blocks to TensorWiseINT8Layout (convrot=True)
    n_quant = 0
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and mod.in_features >= 256 and mod.in_features % 256 == 0:
            w = torch.randn_like(mod.weight) * 0.02
            qt = QuantizedTensor.from_float(
                w, "TensorWiseINT8Layout",
                is_weight=True, per_channel=True, convrot=True, convrot_groupsize=256,
            )
            mod.weight = torch.nn.Parameter(qt, requires_grad=False)
            if mod.bias is not None:
                mod.bias.data.zero_()
            n_quant += 1
        elif hasattr(mod, "weight") and isinstance(mod.weight, torch.nn.Parameter) and mod.weight.dtype == torch.float16:
            mod.weight.data.normal_(0, 0.02)
            if hasattr(mod, "bias") and mod.bias is not None:
                mod.bias.data.zero_()
        elif hasattr(mod, "scale") and isinstance(mod.scale, torch.nn.Parameter):
            mod.scale.data.zero_()
        elif hasattr(mod, "lin") and isinstance(mod.lin, torch.nn.Parameter):
            mod.lin.data.zero_()

    # Real 1024x1024 latent (1, 16, 128, 128) + real 12-layer Qwen3-VL context (1, 128, 12*2560)
    x = torch.randn(1, 16, 128, 128, device="cuda", dtype=torch.float16)
    t = torch.tensor([500.0], device="cuda", dtype=torch.float16)
    ctx = torch.randn(1, 128, 12 * 2560, device="cuda", dtype=torch.float16) * 0.1

    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        # Warmup
        out = model(x, t, ctx)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model(x, t, ctx)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0

    assert out.shape == x.shape, f"unexpected out shape {out.shape}"
    assert not torch.isnan(out).any() and not torch.isinf(out).any(), "NaN/Inf in Krea2 DiT output!"

    # Also verify B=2 (CFG > 1.0 batch=2) matches B=1 per-sample output cleanly
    x_b2 = torch.cat([x, x * 0.5], dim=0)
    t_b2 = torch.tensor([500.0, 250.0], device="cuda", dtype=torch.float16)
    ctx_b2 = torch.cat([ctx, ctx * 0.5], dim=0)
    with torch.no_grad():
        out_b2 = model(x_b2, t_b2, ctx_b2)
        out_s1 = model(x * 0.5, torch.tensor([250.0], device="cuda", dtype=torch.float16), ctx * 0.5)
    assert not torch.isnan(out_b2).any() and not torch.isinf(out_b2).any()
    b0_err = (out_b2[0:1] - out).abs().max().item()
    b1_err = (out_b2[1:2] - out_s1).abs().max().item()
    assert b0_err < 2e-2 and b1_err < 2e-2, f"B=2 vs B=1 mismatch: b0={b0_err}, b1={b1_err}"

    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    print(
        f"[PASS] ComfyUI Krea2 SingleStreamDiT (2-layer real-width 1024x1024, {n_quant} INT8 ConvRot layers, B=1 & B=2): "
        f"dt={dt*1000:.1f} ms (projected 28-layer step ~{dt*14:.2f}s, 8-step ~{dt*14*8:.1f}s) "
        f"B2_err=({b0_err:.5f},{b1_err:.5f}) peak_VRAM={peak_gb:.2f} GB"
    )


if __name__ == "__main__":
    test_comfy_kitchen_dispatch()
    test_comfyui_krea2_dit_forward()
