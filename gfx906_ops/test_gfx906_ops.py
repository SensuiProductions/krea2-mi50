#!/usr/bin/env python3
"""Comprehensive numerical accuracy & performance test suite for native gfx906 HIP ops."""
from __future__ import annotations

import time
import torch
import torch.nn.functional as F

from ops_runtime import (
    quantize_int8_rowwise_hip,
    quantize_int8_tensorwise_hip,
    dequantize_int8_hip,
    int8_gemm_hip,
    flash_attn_fwd_hip,
)


def ref_hadamard(size: int, device="cuda", dtype=torch.float32) -> torch.Tensor:
    h4 = torch.tensor(
        [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
        dtype=dtype, device=device,
    )
    h = h4
    cur = 4
    while cur < size:
        h = torch.kron(h, h4)
        cur *= 4
    return h / (size ** 0.5)


def ref_rotate(x: torch.Tensor, g: int) -> torch.Tensor:
    h = ref_hadamard(g, device=x.device, dtype=torch.float32)
    orig = x.shape
    xf = x.float().reshape(-1, orig[-1] // g, g)
    return torch.matmul(xf, h).reshape(orig)


def test_convrot_and_quant() -> None:
    torch.manual_seed(42)
    for g in (16, 64, 256):
        ks = [g, g * 3, 256 + g] if g < 256 else [256, 2560, 6144, 16384]
        for K in ks:
            for dtype in (torch.float16, torch.bfloat16, torch.float32):
                M = 17
                x = torch.randn(M, K, device="cuda", dtype=dtype)
                q, s = quantize_int8_rowwise_hip(x, convrot_groupsize=g)
                # Reference
                xr = ref_rotate(x, g)
                s_ref = (xr.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-30)
                q_ref = torch.round(xr / s_ref).clamp(-128, 127).to(torch.int8)
                s_err = (s - s_ref).abs().max().item()
                # Allow +-1 rounding tie flip on tiny FP32 butterfly order diff
                q_diff = (q.int() - q_ref.int()).abs()
                max_q_diff = q_diff.max().item()
                pct_exact = (q_diff == 0).float().mean().item() * 100.0
                assert s_err < 1e-4, f"scale err too big g={g} K={K} dt={dtype}: {s_err}"
                assert max_q_diff <= 1 and pct_exact > 99.9, f"quant mismatch g={g} K={K} dt={dtype}: max={max_q_diff} exact={pct_exact:.3f}%"
    print("[PASS] convrot_quant_int8_rowwise (G=16/64/256, K up to 16384, f16/bf16/f32)")


def test_convrot_fused_acts() -> None:
    torch.manual_seed(123)
    M, K = 33, 6144
    x = torch.randn(M, K, device="cuda", dtype=torch.float16)
    rw = torch.randn(K, device="cuda", dtype=torch.float16)
    ms = torch.randn(K, device="cuda", dtype=torch.float16) * 0.1

    for act in ("silu", "gelu_tanh", "rms_norm"):
        q, s = quantize_int8_rowwise_hip(
            x, convrot_groupsize=256, input_act=act,
            rms_weight=rw if act == "rms_norm" else None,
            rms_eps=1e-5, mod_scale=ms,
        )
        xf = x.float()
        if act == "silu":
            xf = F.silu(xf)
        elif act == "gelu_tanh":
            xf = F.gelu(xf, approximate="tanh")
        else:
            xf = F.rms_norm(xf, (K,), rw.float(), 1e-5)
        xf = xf * (1.0 + ms.float())
        xr = ref_rotate(xf, 256)
        s_ref = (xr.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-30)
        q_ref = torch.round(xr / s_ref).clamp(-128, 127).to(torch.int8)
        assert (s - s_ref).abs().max().item() < 1e-4
        assert (q.int() - q_ref.int()).abs().max().item() <= 1
    print("[PASS] convrot fused activations (silu, gelu_tanh, rms_norm + modulation)")


def test_dequant_and_embedding() -> None:
    torch.manual_seed(7)
    for g in (0, 16, 64, 256):
        rows, K = 31, 512 if g == 256 else 256 + g
        q = torch.randint(-127, 127, (rows, K), device="cuda", dtype=torch.int8)
        s = torch.rand(rows, 1, device="cuda", dtype=torch.float32) * 0.05 + 0.01
        for out_dt in (torch.float32, torch.float16, torch.bfloat16):
            out = dequantize_int8_hip(q, s, out_dt, group_size=g)
            ref = q.float() * s
            if g > 0:
                ref = ref_rotate(ref, g)
            ref = ref.to(out_dt)
            err = (out.float() - ref.float()).abs().max().item()
            tol = 1e-4 if out_dt == torch.float32 else (5e-3 if out_dt == torch.float16 else 3e-2)
            assert err < tol, f"dequant err={err} g={g} dt={out_dt}"

        # Embedding gather
        idx = torch.randint(0, rows, (2, 19), device="cuda", dtype=torch.int64)
        emb = dequantize_int8_hip(q, s, torch.float16, group_size=g, indices=idx)
        full_ref = q.float() * s
        if g > 0:
            full_ref = ref_rotate(full_ref, g)
        emb_ref = full_ref[idx].to(torch.float16)
        assert (emb.float() - emb_ref.float()).abs().max().item() < 5e-3
    print("[PASS] dequantize_int8 (simple + convrot + embedding gather, f16/bf16/f32)")


def test_int8_gemm_and_gemv() -> None:
    torch.manual_seed(99)
    cases = [
        (1, 128, 256),      # small-M GEMV
        (4, 257, 640),      # small-M unaligned N
        (8, 512, 12),       # Krea 2 txtfusion.projector K=12
        (16, 33, 13),       # odd K not divisible by 4
        (37, 5, 256),       # odd N on big-tile path (alignment guard)
        (197, 263, 256),    # big-tile unaligned M, N
        (256, 512, 640),    # big-tile aligned
    ]
    for M, N, K in cases:
        a = torch.randint(-64, 64, (M, K), device="cuda", dtype=torch.int8)
        b = torch.randint(-64, 64, (N, K), device="cuda", dtype=torch.int8)
        sa = torch.rand(M, device="cuda", dtype=torch.float32) * 0.02 + 0.005
        sb_vec = torch.rand(N, device="cuda", dtype=torch.float32) * 0.02 + 0.005
        sb_sca = torch.tensor(0.015, device="cuda", dtype=torch.float32)
        bias = torch.randn(N, device="cuda", dtype=torch.float16) * 0.1
        res = torch.randn(M, N, device="cuda", dtype=torch.float16) * 0.1
        rscale = torch.randn(N, device="cuda", dtype=torch.float16) * 0.5

        ref_mm = a.float() @ b.float().T
        for out_dt in (torch.float16, torch.bfloat16, torch.float32):
            rtol, atol = (1e-5, 1e-4) if out_dt == torch.float32 else ((2e-3, 1e-3) if out_dt == torch.float16 else (1.5e-2, 1e-2))
            # Simple (no bias/res, per-channel sb)
            c = int8_gemm_hip(a, b, sa, sb_vec, out_dtype=out_dt)
            c_ref = (ref_mm * sa[:, None] * sb_vec[None, :]).to(out_dt)
            torch.testing.assert_close(c, c_ref, rtol=rtol, atol=atol)

            # Full epilogue (scalar sb + bias + residual + res_scale)
            c2 = int8_gemm_hip(a, b, sa, sb_sca, out_dtype=out_dt, bias=bias, residual=res, residual_scale=rscale)
            c2_ref = (res.float() + rscale.float()[None, :] * (ref_mm * sa[:, None] * sb_sca + bias.float()[None, :])).to(out_dt)
            torch.testing.assert_close(c2, c2_ref, rtol=rtol, atol=atol)

    # Krea 2 txtfusion.projector long-prompt M > 65535 (tests 1D grid > 65535!)
    M_big, N_big, K_big = 100000, 1, 12
    a_big = torch.randint(-64, 64, (M_big, K_big), device="cuda", dtype=torch.int8)
    b_big = torch.randint(-64, 64, (N_big, K_big), device="cuda", dtype=torch.int8)
    sa_big = torch.rand(M_big, device="cuda", dtype=torch.float32) * 0.02 + 0.005
    sb_big = torch.rand(N_big, device="cuda", dtype=torch.float32) * 0.02 + 0.005
    c_big = int8_gemm_hip(a_big, b_big, sa_big, sb_big, out_dtype=torch.float16)
    c_big_ref = ((a_big.float() @ b_big.float().T) * sa_big[:, None] * sb_big[None, :]).to(torch.float16)
    torch.testing.assert_close(c_big, c_big_ref, rtol=2e-3, atol=1e-3)

    # Odd K > 256 without ConvRot (tests alignment guard in rowwise quant/dequant)
    x_odd = torch.randn(19, 259, device="cuda", dtype=torch.float16)
    q_odd, s_odd = quantize_int8_rowwise_hip(x_odd, convrot_groupsize=0)
    dq_odd = dequantize_int8_hip(q_odd, s_odd, torch.float16, group_size=0)
    assert (dq_odd.float() - x_odd.float()).abs().max().item() < 0.05

    # K > 12288 (2-pass non-LDS path) with K % 256 != 0
    for g, K_hi in [(16, 12304), (64, 12352), (0, 12291)]:
        x_hi = torch.randn(4, K_hi, device="cuda", dtype=torch.float16)
        q_hi, s_hi = quantize_int8_rowwise_hip(x_hi, convrot_groupsize=g)
        xr_hi = ref_rotate(x_hi, g) if g > 0 else x_hi.float()
        s_hi_ref = (xr_hi.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-30)
        q_hi_ref = torch.round(xr_hi / s_hi_ref).clamp(-128, 127).to(torch.int8)
        assert (s_hi - s_hi_ref).abs().max().item() < 1e-4
        assert (q_hi.int() - q_hi_ref.int()).abs().max().item() <= 1

    # K = 0 GEMM must return exact zero / bias / residual (never uninitialized memory!)
    a0 = torch.empty((4, 0), device="cuda", dtype=torch.int8)
    b0 = torch.empty((8, 0), device="cuda", dtype=torch.int8)
    sa0 = torch.ones((4,), device="cuda", dtype=torch.float32)
    sb0 = torch.ones((8,), device="cuda", dtype=torch.float32)
    bias0 = torch.full((8,), 3.0, device="cuda", dtype=torch.float16)
    c0 = int8_gemm_hip(a0, b0, sa0, sb0, out_dtype=torch.float16)
    assert (c0 == 0).all(), f"K=0 GEMM non-zero: {c0}"
    c0b = int8_gemm_hip(a0, b0, sa0, sb0, out_dtype=torch.float16, bias=bias0)
    assert torch.allclose(c0b, torch.full((4, 8), 3.0, device="cuda", dtype=torch.float16))

    # Unaligned contiguous slice views (data_ptr % 16 != 0)
    buf_f32 = torch.randn(16 * 256 + 1, device="cuda", dtype=torch.float32)
    x_un = buf_f32[1:].view(16, 256)
    q_un, s_un = quantize_int8_rowwise_hip(x_un, convrot_groupsize=256)
    q_al, s_al = quantize_int8_rowwise_hip(x_un.clone(), convrot_groupsize=256)
    assert torch.equal(q_un, q_al) and torch.equal(s_un, s_al)

    # Verify tensorwise quant (including empty tensor, zero scale, and huge ratio)
    x = torch.randn(64, 256, device="cuda", dtype=torch.float16)
    qt, st = quantize_int8_tensorwise_hip(x)
    st_ref = (x.float().abs().max() / 127.0).clamp(min=1e-30)
    qt_ref = torch.round(x.float() / st_ref).clamp(-128, 127).to(torch.int8)
    assert abs(st.item() - st_ref.item()) < 1e-5
    assert (qt.int() - qt_ref.int()).abs().max().item() <= 1

    q_empty, s_empty = quantize_int8_tensorwise_hip(torch.empty((0, 256), device="cuda", dtype=torch.float16))
    assert abs(s_empty.item() - 1e-30) < 1e-35
    q_zero_s, _ = quantize_int8_tensorwise_hip(
        torch.tensor([[0.0, 1.0, -1.0]], device="cuda", dtype=torch.float16),
        scale=torch.tensor(0.0, device="cuda", dtype=torch.float32),
    )
    assert q_zero_s.tolist() == [[0, 127, -128]]
    print("[PASS] int8_gemm & int8_gemv (incl. M=100k K=12, K=0, K>12288 non-256-mult, unaligned slices, empty/zero-scale tensorwise)")


def test_flash_attn() -> None:
    torch.manual_seed(2026)
    cases = [
        # (B, Hq, Hkv, Lq, Lkv, D, causal, mask_mode, dtype)
        (1, 8, 8, 137, 211, 128, False, None, torch.float16),
        (1, 48, 12, 129, 129, 128, False, None, torch.float16),  # Krea 2 GQA!
        (2, 16, 4, 257, 257, 128, True, None, torch.float16),    # Qwen3-VL causal GQA!
        (1, 8, 8, 97, 131, 64, False, None, torch.float16),      # D=64!
        (1, 4, 4, 73, 101, 80, False, None, torch.bfloat16),     # D=80 BF16!
        (1, 4, 4, 71, 89, 33, False, None, torch.float16),       # Odd D=33 alignment guard!
        (1, 4, 4, 71, 89, 60, False, None, torch.float16),       # Non-8-mult D=60!
        (1, 8, 8, 65, 95, 128, False, "bool", torch.float16),    # Bool mask (including all-masked row)
        (1, 8, 8, 65, 95, 128, False, "float", torch.float16),   # Additive float mask
        (1, 8, 4, 73, 101, 128, True, None, torch.float32),      # Full FP32 causal GQA
        (1, 8, 4, 65, 95, 96, False, "bool", torch.bfloat16),    # Full-range BF16 bool mask
        (1, 32, 8, 1, 512, 128, False, "f32_min", torch.float16),# LLM KV-cache decode L_q=1 + finfo.min mask
    ]
    for B, Hq, Hkv, Lq, Lkv, D, causal, mask_mode, dtype in cases:
        q = torch.randn(B, Hq, Lq, D, device="cuda", dtype=dtype) * 0.5
        k = torch.randn(B, Hkv, Lkv, D, device="cuda", dtype=dtype) * 0.5
        v = torch.randn(B, Hkv, Lkv, D, device="cuda", dtype=dtype) * 0.5
        mask = None
        if mask_mode == "bool":
            mask = torch.rand(B, 1, Lq, Lkv, device="cuda") > 0.3
            mask[:, :, 0, :] = False  # Test all-masked row -> must output 0, not NaN!
        elif mask_mode == "float":
            mask = torch.randn(B, 1, 1, Lkv, device="cuda", dtype=torch.float32) * 0.5
        elif mask_mode == "f32_min":
            mask = torch.zeros(B, 1, 1, Lkv, device="cuda", dtype=torch.float32)
            mask[:, :, :, Lkv // 2:] = torch.finfo(torch.float32).min

        out = flash_attn_fwd_hip(q, k, v, attn_mask=mask, is_causal=causal)
        assert not torch.isnan(out).any(), f"NaN in FA output for ({B},{Hq},{Hkv},{Lq},{Lkv},{D},{dtype})"

        # Reference in FP32
        kr = k.float().repeat_interleave(Hq // Hkv, dim=1)
        vr = v.float().repeat_interleave(Hq // Hkv, dim=1)
        scores = torch.matmul(q.float(), kr.transpose(-1, -2)) * (D ** -0.5)
        if causal:
            cm = torch.triu(torch.ones(Lq, Lkv, device="cuda", dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(cm, float("-inf"))
        if mask is not None:
            if mask.dtype == torch.bool:
                scores = scores.masked_fill(~mask, float("-inf"))
            else:
                scores = scores + mask.float()
        probs = torch.softmax(scores, dim=-1)
        probs = torch.nan_to_num(probs, nan=0.0)
        ref = torch.matmul(probs, vr).to(dtype)

        err = (out.float() - ref.float()).abs().max().item()
        mean_err = (out.float() - ref.float()).abs().mean().item()
        tol = 1e-5 if dtype == torch.float32 else (3e-3 if dtype == torch.float16 else 2e-2)
        assert err < tol, f"FA mismatch ({B},{Hq},{Hkv},{Lq},{Lkv},{D},causal={causal},mask={mask_mode},{dtype}): max={err} mean={mean_err}"

    # Verify BF16 & FP32 dynamic range (>65504 must NOT overflow to Inf/NaN, 1e-9 must NOT underflow to 0!)
    q_bf = torch.randn(1, 4, 64, 64, device="cuda", dtype=torch.bfloat16) * 0.3
    k_bf = torch.randn(1, 4, 64, 64, device="cuda", dtype=torch.bfloat16) * 0.3
    v_bf_big = torch.randn(1, 4, 64, 64, device="cuda", dtype=torch.bfloat16) * 0.3
    v_bf_big[0, 0, 0, 0] = 100000.0
    out_bf_big = flash_attn_fwd_hip(q_bf, k_bf, v_bf_big)
    assert torch.isfinite(out_bf_big).all(), "BF16 >65504 overflowed to Inf/NaN!"
    v_bf_tiny = torch.ones(1, 4, 64, 64, device="cuda", dtype=torch.bfloat16) * 1e-9
    out_bf_tiny = flash_attn_fwd_hip(q_bf, k_bf, v_bf_tiny)
    assert out_bf_tiny.abs().min().item() > 5e-10, f"BF16 1e-9 underflowed: {out_bf_tiny.abs().min().item()}"

    q_f32_big = torch.randn(1, 4, 64, 64, device="cuda", dtype=torch.float32) * 1e5
    k_f32 = torch.randn(1, 4, 64, 64, device="cuda", dtype=torch.float32) * 1e-5
    v_f32 = torch.randn(1, 4, 64, 64, device="cuda", dtype=torch.float32)
    out_f32_big = flash_attn_fwd_hip(q_f32_big, k_f32, v_f32)
    assert torch.isfinite(out_f32_big).all(), "FP32 large Q overflowed to Inf/NaN!"

    # L_kv == 0 must return exact zeros (never uninitialized memory)
    out_lkv0 = flash_attn_fwd_hip(
        torch.randn(1, 4, 8, 64, device="cuda", dtype=torch.float16),
        torch.empty(1, 4, 0, 64, device="cuda", dtype=torch.float16),
        torch.empty(1, 4, 0, 64, device="cuda", dtype=torch.float16),
    )
    assert (out_lkv0 == 0).all()

    print("[PASS] flash_attn_fwd_hip (f16 fdot2 + full-range f32/bf16 fmaf, D=33..128, GQA, causal, masks, L_q=1 decode, L_kv=0)")

    # Test Q-chunked SDPA fallback for large-D VAE (D=384, L=16384 -> O(N) VRAM!)
    from gfx906_ops.comfy_kitchen_gfx906 import _chunked_sdpa_fwd
    with torch.inference_mode():
        qv = torch.randn(1, 1, 16384, 384, device="cuda", dtype=torch.float16) * 0.2
        kv = torch.randn(1, 1, 16384, 384, device="cuda", dtype=torch.float16) * 0.2
        vv = torch.randn(1, 1, 16384, 384, device="cuda", dtype=torch.float16) * 0.2
        torch.cuda.reset_peak_memory_stats()
        out_c = _chunked_sdpa_fwd(qv, kv, vv)
        peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        # Spot check first 64 rows against exact FP32 reference
        s_ref = torch.matmul(qv[:, :, :64].float(), kv.float().transpose(-2, -1)) * (384 ** -0.5)
        ref_64 = torch.matmul(torch.softmax(s_ref, dim=-1), vv.float()).to(torch.float16)
        err = (out_c[:, :, :64].float() - ref_64.float()).abs().max().item()
        assert err < 3e-3, f"Chunked SDPA D=384 mismatch: {err}"
        assert peak_mb < 400, f"Chunked SDPA D=384 VRAM too high: {peak_mb:.1f} MB"
        print(f"[PASS] chunked_sdpa_fwd (VAE D=384, L=16384: max_err={err:.5f}, peak_VRAM={peak_mb:.1f} MB)")


def benchmark_krea2_hotpath() -> None:
    print("\n=== Krea 2 1024x1024 Real Hotpath Benchmarks on MI50 (gfx906) ===")
    # 1. End-to-end ConvRot Quant + Fused INT8 GEMM (MLP & Attn shapes)
    for M, N, K in [(4352, 6144, 6144), (4352, 16384, 6144), (4352, 6144, 16384)]:
        x = torch.randn(M, K, device="cuda", dtype=torch.float16)
        w = torch.randint(-64, 64, (N, K), device="cuda", dtype=torch.int8)
        ws = torch.rand(N, device="cuda", dtype=torch.float32) * 0.01
        # Warmup
        xq, xs = quantize_int8_rowwise_hip(x, convrot_groupsize=256)
        y = int8_gemm_hip(xq, w, xs, ws, out_dtype=torch.float16)
        torch.cuda.synchronize()
        iters = 8
        t0 = time.perf_counter()
        for _ in range(iters):
            xq, xs = quantize_int8_rowwise_hip(x, convrot_groupsize=256)
            y = int8_gemm_hip(xq, w, xs, ws, out_dtype=torch.float16)
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) / iters * 1000.0
        eff_tops = (2.0 * M * N * K) / (dt_ms * 1e9)
        print(f"ConvRot+INT8_Linear M={M:4d} N={N:5d} K={K:5d}: {dt_ms:6.2f} ms  (effective {eff_tops:5.2f} TOPS)")

    # 2. FlashAttention-2 on Krea 2 1024x1024 (L=4352) AND 1024x1024 + StyleRef (L=8448)!
    for label, L in [("1024x1024 T2I (L=4352)", 4352), ("1024x1024 + StyleRef (L=8448)", 8448)]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        q = torch.randn(1, 48, L, 128, device="cuda", dtype=torch.float16) * 0.3
        k = torch.randn(1, 12, L, 128, device="cuda", dtype=torch.float16) * 0.3  # Native GQA Hkv=12!
        v = torch.randn(1, 12, L, 128, device="cuda", dtype=torch.float16) * 0.3
        out = flash_attn_fwd_hip(q, k, v)
        torch.cuda.synchronize()
        iters = 5
        t0 = time.perf_counter()
        for _ in range(iters):
            out = flash_attn_fwd_hip(q, k, v)
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) / iters * 1000.0
        flops = 4.0 * 1 * 48 * L * L * 128
        tflops = flops / (dt_ms * 1e9)
        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        print(f"FlashAttn-2 GQA {label:30s}: {dt_ms:6.2f} ms  ({tflops:5.2f} TFLOPS)  peak_VRAM={peak_gb:.2f} GB")


if __name__ == "__main__":
    test_convrot_and_quant()
    test_convrot_fused_acts()
    test_dequant_and_embedding()
    test_int8_gemm_and_gemv()
    test_flash_attn()
    benchmark_krea2_hotpath()
