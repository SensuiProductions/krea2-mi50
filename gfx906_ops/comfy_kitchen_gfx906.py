"""Native AMD Vega 20 (gfx906 / MI50) backend for comfy_kitchen + PyTorch SDPA.

Registers:
  1. High-priority 'gfx906' backend in comfy_kitchen.registry covering all INT8
     and ConvRot operations using custom Wave64 v_dot4_i32_i8 & Radix-4 Hadamard
     HIP kernels (bypassing broken hipBLASLt torch._int_mm on gfx906).
  2. Transparent Wave64 FlashAttention-2 (fdot2, 28 KiB LDS, O(1) VRAM) hook for
     torch.nn.functional.scaled_dot_product_attention when D <= 128 on gfx906.
"""
from __future__ import annotations

import logging
import os
import sys
import torch
import torch.nn.functional as F

from .ops_runtime import (
    CODE_TO_DTYPE,
    dequantize_int8_hip,
    flash_attn_fwd_hip,
    int8_gemm_hip,
    quantize_int8_rowwise_hip,
    quantize_int8_tensorwise_hip,
)

logger = logging.getLogger("comfy_kitchen.gfx906")

_SUPPORTED_CONVROT_GROUPS = (16, 64, 256)
_FUSED_ACTS = (None, "none", "gelu_tanh", "rms_norm")
_ORIG_SDPA = None
_INSTALLED = False


def is_gfx906_device(device: torch.device | None = None) -> bool:
    if getattr(torch.version, "hip", None) is None:
        return False
    if not torch.cuda.is_available():
        return False
    try:
        dev = torch.cuda.current_device() if device is None else device
        arch = torch.cuda.get_device_properties(dev).gcnArchName.split(":")[0]
        return arch == "gfx906"
    except Exception:
        return False


# ============================================================================
# comfy_kitchen Backend Implementations
# ============================================================================

def quantize_int8_rowwise(
    x: torch.Tensor,
    stochastic_rounding: int | None = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if stochastic_rounding:
        from comfy_kitchen.backends import eager
        return eager.quantize_int8_rowwise(x, stochastic_rounding=stochastic_rounding)
    q, s = quantize_int8_rowwise_hip(x, convrot_groupsize=0)
    return q, s.reshape(*x.shape[:-1], 1)


def quantize_int8_tensorwise(
    x: torch.Tensor,
    scale: torch.Tensor | float | str | None = None,
    stochastic_rounding: int | None = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if stochastic_rounding:
        from comfy_kitchen.backends import eager
        return eager.quantize_int8_tensorwise(x, scale=scale, stochastic_rounding=stochastic_rounding)
    if scale is None or (isinstance(scale, str) and scale == "recalculate"):
        scale_t = None
    elif isinstance(scale, torch.Tensor):
        scale_t = scale
    else:
        scale_t = torch.tensor(float(scale), device=x.device, dtype=torch.float32)
    return quantize_int8_tensorwise_hip(x, scale=scale_t)


def quantize_and_rotate_rowwise(
    x: torch.Tensor,
    h: torch.Tensor,
    group_size: int,
    stochastic_rounding: int | None = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if stochastic_rounding or group_size not in _SUPPORTED_CONVROT_GROUPS:
        from comfy_kitchen.backends import eager
        return eager.quantize_and_rotate_rowwise(x, h, group_size, stochastic_rounding=stochastic_rounding)
    q, s = quantize_int8_rowwise_hip(x, convrot_groupsize=group_size)
    return q, s.reshape(*x.shape[:-1], 1)


def quantize_int8_convrot_weight(
    weight: torch.Tensor,
    group_size: int,
    stochastic_rounding: int | None = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if stochastic_rounding or group_size not in _SUPPORTED_CONVROT_GROUPS:
        from comfy_kitchen.backends import eager
        return eager.quantize_int8_convrot_weight(weight, group_size, stochastic_rounding=stochastic_rounding)
    q, s = quantize_int8_rowwise_hip(weight, convrot_groupsize=group_size)
    return q, s.reshape(*weight.shape[:-1], 1)


def _classify_simple_scale(q: torch.Tensor, scale: torch.Tensor) -> int | None:
    """Return HIP scale_mode (0=scalar, 1=per-row, 2=per-element) or None to fall back to eager."""
    if q.ndim == 0:
        return None
    if scale.numel() == 1:
        return 0
    if tuple(scale.shape) == tuple(q.shape):
        return 2
    if (
        scale.ndim == q.ndim
        and tuple(scale.shape[:-1]) == tuple(q.shape[:-1])
        and scale.shape[-1] == 1
    ):
        return 1
    return None


def dequantize_int8_simple(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    mode = _classify_simple_scale(q, scale)
    if mode is None:
        from comfy_kitchen.backends import eager
        return eager.dequantize_int8_simple(q, scale)
    return dequantize_int8_hip(q, scale, torch.float32, group_size=0, scale_mode=mode)


def dequantize_int8_simple_dtype(
    q: torch.Tensor, scale: torch.Tensor, output_dtype_code: int
) -> torch.Tensor:
    mode = _classify_simple_scale(q, scale)
    if mode is None:
        from comfy_kitchen.backends import eager
        return eager.dequantize_int8_simple_dtype(q, scale, output_dtype_code)
    return dequantize_int8_hip(q, scale, CODE_TO_DTYPE[output_dtype_code], group_size=0, scale_mode=mode)


def dequantize_int8_convrot_weight(
    q: torch.Tensor, scale: torch.Tensor, group_size: int
) -> torch.Tensor:
    if q.ndim != 2 or group_size not in _SUPPORTED_CONVROT_GROUPS or (q.shape[-1] % group_size) != 0:
        from comfy_kitchen.backends import eager
        return eager.dequantize_int8_convrot_weight(q, scale, group_size)
    return dequantize_int8_hip(q, scale, torch.float32, group_size=group_size)


def dequantize_int8_convrot_weight_dtype(
    q: torch.Tensor, scale: torch.Tensor, group_size: int, output_dtype_code: int
) -> torch.Tensor:
    if q.ndim != 2 or group_size not in _SUPPORTED_CONVROT_GROUPS or (q.shape[-1] % group_size) != 0:
        from comfy_kitchen.backends import eager
        return eager.dequantize_int8_convrot_weight_dtype(q, scale, group_size, output_dtype_code)
    return dequantize_int8_hip(q, scale, CODE_TO_DTYPE[output_dtype_code], group_size=group_size)


def dequantize_int8_embedding(
    q: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    group_size: int,
    output_dtype_code: int,
    tiled: bool = False,
) -> torch.Tensor:
    if tiled:
        from comfy_kitchen.backends import eager
        return eager.dequantize_int8_embedding(q, scale, indices, group_size, output_dtype_code, tiled=True)
    if scale.ndim >= 2:
        if scale.shape[0] != q.shape[0] or scale.numel() != q.shape[0]:
            from comfy_kitchen.backends import eager
            return eager.dequantize_int8_embedding(q, scale, indices, group_size, output_dtype_code, tiled=False)
        scale_mode = 1
    elif scale.numel() == 1:
        scale_mode = 0
    else:
        from comfy_kitchen.backends import eager
        return eager.dequantize_int8_embedding(q, scale, indices, group_size, output_dtype_code, tiled=False)
    return dequantize_int8_hip(
        q, scale, CODE_TO_DTYPE[output_dtype_code],
        group_size=group_size if group_size > 0 else 0,
        indices=indices,
        scale_mode=scale_mode,
    )


def int8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    convrot: bool = False,
    convrot_groupsize: int = 256,
    input_act: str | None = None,
    input_act_weight: torch.Tensor | None = None,
    input_act_eps: float = 0.0,
    residual: torch.Tensor | None = None,
    residual_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    from comfy_kitchen.backends._activations import apply_input_act, apply_residual

    if residual is not None and residual_scale is None:
        raise ValueError("residual requires residual_scale")

    if input_act == "rms_norm":
        if input_act_weight is None:
            raise ValueError("input_act 'rms_norm' requires act_weight")
        if input_act_weight.numel() != x.shape[-1]:
            raise ValueError(
                f"input_act_weight must have {x.shape[-1]} elements, got {input_act_weight.numel()}"
            )

    if input_act not in _FUSED_ACTS:
        x = apply_input_act(x, input_act, input_act_weight, input_act_eps)
        fused_act = None
        rms_w = None
    else:
        fused_act = input_act
        rms_w = input_act_weight

    orig_shape = x.shape
    K = orig_shape[-1]
    N = weight.shape[0]
    if K != weight.shape[-1]:
        raise ValueError(f"Input and weight inner dimensions must match, got {K} and {weight.shape[-1]}")
    if weight_scale.numel() not in (1, N):
        raise ValueError(
            f"INT8 weight scale must be scalar or per-output-channel, got {tuple(weight_scale.shape)} "
            f"for weight shape {tuple(weight.shape)}"
        )
    if bias is not None and bias.numel() != N:
        raise ValueError(f"bias must have {N} elements, got {tuple(bias.shape)}")

    x_2d = x.reshape(-1, K)
    weight = weight.to(device=x.device).contiguous()
    g = convrot_groupsize if convrot else 0
    if g != 0 and (g not in _SUPPORTED_CONVROT_GROUPS or (K % g) != 0):
        raise ValueError(f"Unsupported convrot_groupsize={g} for K={K}")

    x_q, x_scale = quantize_int8_rowwise_hip(
        x_2d,
        convrot_groupsize=g,
        input_act=fused_act,
        rms_weight=rms_w,
        rms_eps=input_act_eps,
    )

    # Fuse residual into GEMM epilogue ONLY when residual matches output shape and
    # residual_scale is truly scalar OR per-output-channel along the last dim [..., N].
    rs_fusable = (
        residual_scale is not None
        and residual_scale.device == x.device
        and (
            residual_scale.numel() == 1
            or (
                residual_scale.numel() == N
                and residual_scale.ndim >= 1
                and residual_scale.shape[-1] == N
            )
        )
    )
    fuse_res = (
        residual is not None
        and residual.device == x.device
        and residual.shape == (*orig_shape[:-1], N)
        and rs_fusable
    )
    out = int8_gemm_hip(
        x_q,
        weight,
        x_scale,
        weight_scale,
        out_dtype=out_dtype,
        bias=bias,
        residual=residual if fuse_res else None,
        residual_scale=residual_scale if fuse_res else None,
    )
    out = out.reshape(*orig_shape[:-1], N)
    if residual is not None and not fuse_res:
        out = apply_residual(out, residual, residual_scale)
    return out


def int8_linear_modulated(
    x: torch.Tensor,
    modulation_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    convrot: bool = False,
    convrot_groupsize: int = 256,
) -> torch.Tensor:
    orig_shape = x.shape
    K = orig_shape[-1]
    N = weight.shape[0]
    if K != weight.shape[-1]:
        raise ValueError(f"Input and weight inner dimensions must match, got {K} and {weight.shape[-1]}")
    if modulation_scale.numel() != K:
        raise ValueError(
            f"modulation_scale must contain one batch-one row of {K} values, got {modulation_scale.numel()}"
        )
    if weight_scale.numel() not in (1, N):
        raise ValueError(
            f"INT8 weight scale must be scalar or per-output-channel, got {tuple(weight_scale.shape)}"
        )
    if bias is not None and bias.numel() != N:
        raise ValueError(f"bias must have {N} elements, got {tuple(bias.shape)}")
    g = convrot_groupsize if convrot else 0
    if g != 0 and (g not in _SUPPORTED_CONVROT_GROUPS or (K % g) != 0):
        raise ValueError(f"Unsupported convrot_groupsize={g} for K={K}")

    x_2d = x.reshape(-1, K)
    weight = weight.to(device=x.device).contiguous()
    x_q, x_scale = quantize_int8_rowwise_hip(
        x_2d,
        convrot_groupsize=g,
        mod_scale=modulation_scale.reshape(-1),
    )
    out = int8_gemm_hip(x_q, weight, x_scale, weight_scale, out_dtype=out_dtype, bias=bias)
    return out.reshape(*orig_shape[:-1], N)


def int8_linear_rms_modulated(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    modulation_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    convrot: bool = False,
    convrot_groupsize: int = 256,
) -> torch.Tensor:
    orig_shape = x.shape
    K = orig_shape[-1]
    N = weight.shape[0]
    if K != weight.shape[-1]:
        raise ValueError(f"Input and weight inner dimensions must match, got {K} and {weight.shape[-1]}")
    if norm_weight.numel() != K or modulation_scale.numel() != K:
        raise ValueError(
            f"norm_weight and modulation_scale must each contain {K} values, "
            f"got {norm_weight.numel()} and {modulation_scale.numel()}"
        )
    if weight_scale.numel() not in (1, N):
        raise ValueError(
            f"INT8 weight scale must be scalar or per-output-channel, got {tuple(weight_scale.shape)}"
        )
    if bias is not None and bias.numel() != N:
        raise ValueError(f"bias must have {N} elements, got {tuple(bias.shape)}")
    g = convrot_groupsize if convrot else 0
    if g != 0 and (g not in _SUPPORTED_CONVROT_GROUPS or (K % g) != 0):
        raise ValueError(f"Unsupported convrot_groupsize={g} for K={K}")

    x_2d = x.reshape(-1, K)
    weight = weight.to(device=x.device).contiguous()
    x_q, x_scale = quantize_int8_rowwise_hip(
        x_2d,
        convrot_groupsize=g,
        input_act="rms_norm",
        rms_weight=norm_weight.reshape(-1),
        rms_eps=norm_eps,
        mod_scale=modulation_scale.reshape(-1),
    )
    out = int8_gemm_hip(x_q, weight, x_scale, weight_scale, out_dtype=out_dtype, bias=bias)
    return out.reshape(*orig_shape[:-1], N)


def _build_constraints() -> dict:
    from comfy_kitchen.constraints import (
        ExactDims,
        FunctionConstraints,
        ParamConstraint,
        ValidationResult,
    )

    dev = frozenset({"cuda", "hip"})
    floats = frozenset({torch.float32, torch.float16, torch.bfloat16})
    int8_t = frozenset({torch.int8})
    int8_2d = ParamConstraint(dtypes=int8_t, shape_rules=(ExactDims(2),))
    float_param = ParamConstraint(dtypes=floats)

    def _no_sr_rule(kwargs):
        sr = kwargs.get("stochastic_rounding", 0)
        if sr:
            return ValidationResult.fail("stochastic_rounding", "falls back to eager")
        return ValidationResult.ok()

    def _convrot_group_rule(kwargs):
        if kwargs.get("convrot", True):
            g = kwargs.get("convrot_groupsize", kwargs.get("group_size", 256))
            if g not in _SUPPORTED_CONVROT_GROUPS:
                return ValidationResult.fail("group_size", f"unsupported group_size {g}")
        return ValidationResult.ok()

    def _embedding_rule(kwargs):
        if kwargs.get("tiled", False):
            return ValidationResult.fail("tiled", "gfx906 uses row-major weights")
        g = kwargs.get("group_size", 0)
        if g > 0 and g not in _SUPPORTED_CONVROT_GROUPS:
            return ValidationResult.fail("group_size", f"unsupported {g}")
        return ValidationResult.ok()

    def _int8_linear_rule(kwargs):
        if kwargs.get("convrot", False):
            g = kwargs.get("convrot_groupsize", 256)
            if g not in _SUPPORTED_CONVROT_GROUPS:
                return ValidationResult.fail("convrot_groupsize", f"unsupported {g}")
        out_dt = kwargs.get("out_dtype", torch.bfloat16)
        if out_dt not in floats:
            return ValidationResult.fail("out_dtype", f"unsupported {out_dt}")
        return ValidationResult.ok()

    return {
        "int8_linear": FunctionConstraints(
            params={"x": float_param, "weight": int8_2d},
            default_devices=dev,
            call_rules=(_int8_linear_rule,),
        ),
        "int8_linear_modulated": FunctionConstraints(
            params={"x": float_param, "modulation_scale": float_param, "weight": int8_2d},
            default_devices=dev,
            call_rules=(_int8_linear_rule,),
        ),
        "int8_linear_rms_modulated": FunctionConstraints(
            params={
                "x": float_param,
                "norm_weight": float_param,
                "modulation_scale": float_param,
                "weight": int8_2d,
            },
            default_devices=dev,
            call_rules=(_int8_linear_rule,),
        ),
        "quantize_int8_rowwise": FunctionConstraints(
            params={"x": float_param},
            default_devices=dev,
            call_rules=(_no_sr_rule,),
        ),
        "quantize_int8_tensorwise": FunctionConstraints(
            params={"x": float_param},
            default_devices=dev,
            call_rules=(_no_sr_rule,),
        ),
        "quantize_and_rotate_rowwise": FunctionConstraints(
            params={"x": float_param},
            default_devices=dev,
            call_rules=(_no_sr_rule, _convrot_group_rule),
        ),
        "quantize_int8_convrot_weight": FunctionConstraints(
            params={"weight": float_param},
            default_devices=dev,
            call_rules=(_no_sr_rule, _convrot_group_rule),
        ),
        "dequantize_int8_simple": FunctionConstraints(
            params={"q": ParamConstraint(dtypes=int8_t)},
            default_devices=dev,
        ),
        "dequantize_int8_simple_dtype": FunctionConstraints(
            params={"q": ParamConstraint(dtypes=int8_t)},
            default_devices=dev,
        ),
        "dequantize_int8_convrot_weight": FunctionConstraints(
            params={"q": int8_2d},
            default_devices=dev,
            call_rules=(_convrot_group_rule,),
        ),
        "dequantize_int8_convrot_weight_dtype": FunctionConstraints(
            params={"q": int8_2d},
            default_devices=dev,
            call_rules=(_convrot_group_rule,),
        ),
        "dequantize_int8_embedding": FunctionConstraints(
            params={"q": int8_2d},
            default_devices=dev,
            call_rules=(_embedding_rule,),
        ),
    }


# ============================================================================
# Wave64 FlashAttention-2 Hook for torch.nn.functional.scaled_dot_product_attention
# ============================================================================

def _chunked_sdpa_fwd(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float | None = None,
    q_chunk: int | None = None,
) -> torch.Tensor:
    """Memory-efficient O(N) Q-chunked SDPA for large-D (D > 128) non-causal inference (e.g. Qwen Image VAE)."""
    B, H_q, L_q, D = query.shape
    H_kv = key.shape[1]
    L_kv = key.shape[2]
    if H_q != H_kv:
        rep = H_q // H_kv
        key = key.repeat_interleave(rep, dim=1)
        value = value.repeat_interleave(rep, dim=1)
    if q_chunk is None:
        # Cap FP32 softmax score buffer per chunk at ~128 MiB regardless of B * H_q
        bytes_per_row = max(1, B * H_q * L_kv * 4)
        q_chunk = max(1, min(L_q, (128 * 1024 * 1024) // bytes_per_row, 1024))
    s = (D ** -0.5) if scale is None else float(scale)
    k_t = key.transpose(-2, -1)
    out = torch.empty_like(query)
    for start in range(0, L_q, q_chunk):
        end = min(start + q_chunk, L_q)
        scores = torch.matmul(query[:, :, start:end, :], k_t) * s
        probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(value.dtype)
        out[:, :, start:end, :] = torch.matmul(probs, value)
    return out


def _gfx906_sdpa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: float | None = None,
    enable_gqa: bool = False,
) -> torch.Tensor:
    # Reject invalid/unsupported combinations BEFORE inspecting 4D shapes or mask broadcasting
    # so PyTorch's native SDPA handles 2D/3D/5D inputs, grad, D_q!=D_v, and standard errors.
    common_ok = (
        query.ndim == 4
        and key.ndim == 4
        and value.ndim == 4
        and query.is_cuda
        and key.is_cuda
        and value.is_cuda
        and query.device == key.device == value.device
        and query.shape[0] == key.shape[0] == value.shape[0]
        and key.shape[1] == value.shape[1]
        and key.shape[2] == value.shape[2]
        and query.shape[0] > 0
        and query.shape[1] > 0
        and key.shape[1] > 0
        and query.shape[2] > 0
        and key.shape[2] > 0
        and query.shape[3] > 0
        and key.shape[3] == query.shape[3]
        and value.shape[3] == query.shape[3]
        and (query.shape[1] == key.shape[1] or (enable_gqa and query.shape[1] % key.shape[1] == 0))
        and query.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and key.dtype == query.dtype
        and value.dtype == query.dtype
        and dropout_p == 0.0
        and not (attn_mask is not None and is_causal)
        and not query.requires_grad
        and not key.requires_grad
        and not value.requires_grad
    )
    if common_ok:
        mask_ok = True
        if attn_mask is not None:
            if (
                attn_mask.dtype not in (torch.bool, torch.float32, torch.float16, torch.bfloat16)
                or attn_mask.ndim > 4
                or attn_mask.ndim < 2
            ):
                mask_ok = False
            else:
                m_shape = (1,) * (4 - attn_mask.ndim) + tuple(attn_mask.shape)
                if (
                    m_shape[0] not in (1, query.shape[0])
                    or m_shape[1] not in (1, query.shape[1])
                    or m_shape[2] not in (1, query.shape[2])
                    or m_shape[3] not in (1, key.shape[2])
                ):
                    mask_ok = False

        if mask_ok and query.shape[3] <= 128:
            return flash_attn_fwd_hip(
                query, key, value,
                attn_mask=attn_mask,
                is_causal=is_causal,
                scale=scale,
            )
        if (
            attn_mask is None
            and not is_causal
            and query.shape[3] > 128
            and query.shape[0] * query.shape[1] * query.shape[2] * key.shape[2] >= 64 * 1024 * 1024
        ):
            return _chunked_sdpa_fwd(query, key, value, scale=scale)
    return _ORIG_SDPA(
        query, key, value,
        attn_mask=attn_mask,
        dropout_p=dropout_p,
        is_causal=is_causal,
        scale=scale,
        enable_gqa=enable_gqa,
    )


def install() -> bool:
    """Register gfx906 backend in comfy_kitchen and hook SDPA for FlashAttention-2."""
    global _ORIG_SDPA, _INSTALLED
    if _INSTALLED:
        return True
    if os.environ.get("KREA2_GFX906_DISABLE") == "1":
        return False
    if not is_gfx906_device():
        return False

    # 1. Register comfy_kitchen backend
    try:
        from comfy_kitchen.registry import registry

        registry.register(
            name="gfx906",
            module=sys.modules[__name__],
            capabilities=_build_constraints(),
        )
        prio = [p for p in registry._priority if p != "gfx906"]
        registry.set_priority(["gfx906"] + prio)
        # Ensure broken CUDA backend is never selected on ROCm
        if torch.version.cuda is None:
            registry.disable("cuda")
        logger.info("Registered native gfx906 HIP backend in comfy_kitchen (priority=%s)", registry._priority)
    except Exception as exc:
        logger.warning("Failed to register gfx906 backend in comfy_kitchen: %s", exc)
        return False

    # 2. Hook PyTorch SDPA for Wave64 FlashAttention-2 (unless explicitly disabled)
    if os.environ.get("KREA2_GFX906_DISABLE_FA") != "1" and _ORIG_SDPA is None:
        _ORIG_SDPA = F.scaled_dot_product_attention
        F.scaled_dot_product_attention = _gfx906_sdpa
        logger.info("Enabled native gfx906 Wave64 FlashAttention-2 for F.scaled_dot_product_attention")

    _INSTALLED = True
    return True
