"""Low-level zero-copy ctypes wrapper for libkrea2_gfx906_ops.so."""
from __future__ import annotations

import ctypes
import pathlib
import torch

_LIB_PATH = pathlib.Path(__file__).resolve().parent / "libkrea2_gfx906_ops.so"
_LIB = None

DTYPE_TO_CODE = {
    torch.float32: 0,
    torch.float16: 1,
    torch.bfloat16: 2,
}
CODE_TO_DTYPE = {v: k for k, v in DTYPE_TO_CODE.items()}

ACT_TO_CODE = {
    None: 0,
    "none": 0,
    "silu": 1,
    "gelu_tanh": 2,
    "gelu": 2,
    "rms_norm": 3,
}


def get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        lib = ctypes.CDLL(str(_LIB_PATH))
        c_vp = ctypes.c_void_p
        c_i32 = ctypes.c_int32
        c_i64 = ctypes.c_int64
        c_f32 = ctypes.c_float

        lib.krea2_gfx906_quantize_int8_rowwise.argtypes = [
            c_vp, c_i32,          # x, in_code
            c_vp, c_vp,           # q_out, scale_out
            c_i32, c_i32,         # M, K
            c_i32,                # convrot_groupsize
            c_i32,                # act_code
            c_vp, c_i32, c_f32,   # rms_weight, rms_w_code, rms_eps
            c_vp, c_i32,          # mod_scale, mod_code
            c_vp,                 # stream
        ]
        lib.krea2_gfx906_quantize_int8_rowwise.restype = c_i32

        lib.krea2_gfx906_quantize_int8_tensorwise.argtypes = [
            c_vp, c_i32,          # x, in_code
            c_vp, c_vp,           # q_out, scale_out
            c_vp,                 # scratch_u32
            c_i32,                # compute_scale
            c_i64,                # numel
            c_vp,                 # stream
        ]
        lib.krea2_gfx906_quantize_int8_tensorwise.restype = c_i32

        lib.krea2_gfx906_dequantize_int8.argtypes = [
            c_vp, c_vp, c_i32,    # q, scale, scale_mode
            c_vp, c_i32,          # out, out_code
            c_i32, c_i32,         # rows, K
            c_i32,                # group_size
            c_vp,                 # indices
            c_vp,                 # stream
        ]
        lib.krea2_gfx906_dequantize_int8.restype = c_i32

        lib.krea2_gfx906_int8_gemm.argtypes = [
            c_vp, c_vp, c_vp,     # A, B, C
            c_vp, c_vp, c_i32,    # scale_a, scale_b, scale_b_stride
            c_vp, c_i32,          # bias, bias_code
            c_vp, c_i32,          # residual, res_code
            c_vp, c_i32, c_i32,   # res_scale, res_scale_code, res_scale_stride
            c_i32, c_i32, c_i32,  # M, N, K
            c_i32,                # out_code
            c_vp,                 # stream
        ]
        lib.krea2_gfx906_int8_gemm.restype = c_i32

        lib.krea2_gfx906_flash_attn_fwd.argtypes = [
            c_vp, c_vp, c_vp, c_vp,          # Q, K, V, O
            c_i32, c_i32, c_i32,             # B, H_q, H_kv
            c_i32, c_i32, c_i32,             # L_q, L_kv, D
            c_f32, c_i32, c_i32,             # scale, dtype_code, is_causal
            c_vp, c_i32,                     # mask, mask_type
            c_i64, c_i64, c_i64, c_i64,      # m_sb, m_sh, m_sq, m_skv
            c_vp,                            # stream
        ]
        lib.krea2_gfx906_flash_attn_fwd.restype = c_i32

        _LIB = lib
    return _LIB


def _stream(device: torch.device) -> int:
    return int(torch.cuda.current_stream(device).cuda_stream)


def _aligned(t: torch.Tensor) -> torch.Tensor:
    """Ensure 16-byte pointer alignment for vectorized GPU loads/stores."""
    return t.clone() if (t.numel() > 0 and (t.data_ptr() & 15) != 0) else t


def _check(rc: int, op: str) -> None:
    if rc != 0:
        raise RuntimeError(f"libkrea2_gfx906_ops.{op} failed with HIP/status code {rc}")


def quantize_int8_rowwise_hip(
    x: torch.Tensor,
    *,
    convrot_groupsize: int = 0,
    input_act: str | None = None,
    rms_weight: torch.Tensor | None = None,
    rms_eps: float = 1e-6,
    mod_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if x.ndim == 0:
        raise ValueError("quantize_int8_rowwise_hip expects tensor with ndim >= 1")
    x = _aligned(x.contiguous())
    orig_shape = x.shape
    K = orig_shape[-1]
    M = (x.numel() // K) if K > 0 else 0
    if convrot_groupsize != 0:
        if convrot_groupsize not in (16, 64, 256) or (K > 0 and K % convrot_groupsize != 0):
            raise ValueError(f"Unsupported convrot_groupsize={convrot_groupsize} for K={K}")
    q = torch.empty(orig_shape, dtype=torch.int8, device=x.device)
    scale = torch.empty((M, 1), dtype=torch.float32, device=x.device)
    if M == 0 or K == 0:
        if M > 0:
            scale.fill_(1e-30)
        return q, scale
    in_code = DTYPE_TO_CODE[x.dtype]
    act_code = ACT_TO_CODE[input_act]
    rw_ptr = 0
    rw_code = 0
    if rms_weight is not None:
        if rms_weight.numel() != K:
            raise ValueError(f"rms_weight must have {K} elements, got {rms_weight.numel()}")
        rms_weight = _aligned(rms_weight.to(device=x.device).reshape(-1).contiguous())
        rw_ptr = rms_weight.data_ptr()
        rw_code = DTYPE_TO_CODE[rms_weight.dtype]
    ms_ptr = 0
    ms_code = 0
    if mod_scale is not None:
        if mod_scale.numel() != K:
            raise ValueError(f"mod_scale must have {K} elements, got {mod_scale.numel()}")
        mod_scale = _aligned(mod_scale.to(device=x.device).reshape(-1).contiguous())
        ms_ptr = mod_scale.data_ptr()
        ms_code = DTYPE_TO_CODE[mod_scale.dtype]
    rc = get_lib().krea2_gfx906_quantize_int8_rowwise(
        x.data_ptr(), in_code,
        q.data_ptr(), scale.data_ptr(),
        M, K, convrot_groupsize, act_code,
        rw_ptr, rw_code, float(rms_eps),
        ms_ptr, ms_code,
        _stream(x.device),
    )
    _check(rc, "quantize_int8_rowwise")
    return q, scale


def quantize_int8_tensorwise_hip(
    x: torch.Tensor,
    scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    x = x.contiguous()
    q = torch.empty(x.shape, dtype=torch.int8, device=x.device)
    if x.numel() == 0:
        if scale is None:
            return q, torch.full((), 1e-30, dtype=torch.float32, device=x.device)
        return q, scale.to(device=x.device, dtype=torch.float32).reshape(()).contiguous()
    if scale is None:
        scale_t = torch.empty((), dtype=torch.float32, device=x.device)
        scratch = torch.empty((1,), dtype=torch.int32, device=x.device)
        compute_scale = 1
    else:
        scale_t = scale.to(device=x.device, dtype=torch.float32).reshape(()).contiguous()
        scratch = torch.empty((1,), dtype=torch.int32, device=x.device)
        compute_scale = 0
    rc = get_lib().krea2_gfx906_quantize_int8_tensorwise(
        x.data_ptr(), DTYPE_TO_CODE[x.dtype],
        q.data_ptr(), scale_t.data_ptr(),
        scratch.data_ptr(), compute_scale,
        int(x.numel()), _stream(x.device),
    )
    _check(rc, "quantize_int8_tensorwise")
    return q, scale_t


def dequantize_int8_hip(
    q: torch.Tensor,
    scale: torch.Tensor,
    out_dtype: torch.dtype,
    *,
    group_size: int = 0,
    indices: torch.Tensor | None = None,
    scale_mode: int | None = None,
) -> torch.Tensor:
    if q.ndim == 0:
        if indices is not None or group_size != 0:
            raise ValueError("0D q tensor does not support indices or group_size > 0")
        return (q.float() * scale.to(device=q.device, dtype=torch.float32)).to(out_dtype)
    q = _aligned(q.contiguous())
    scale_f32 = _aligned(scale.to(device=q.device, dtype=torch.float32).contiguous())
    K = q.shape[-1]
    src_rows = int(q.numel() // K) if K > 0 else 0
    if group_size != 0:
        if group_size not in (16, 64, 256) or (K > 0 and K % group_size != 0):
            raise ValueError(f"Unsupported group_size={group_size} for K={K}")
    if indices is not None:
        idx_i64 = indices.to(device=q.device, dtype=torch.int64).contiguous()
        idx_flat = idx_i64.reshape(-1)
        rows = int(idx_flat.numel())
        out_shape = (*indices.shape, K)
        idx_ptr = idx_flat.data_ptr()
    else:
        rows = src_rows
        out_shape = q.shape
        idx_ptr = 0

    if scale_mode is None:
        if scale_f32.numel() == 1:
            scale_mode = 0
        elif (
            scale_f32.ndim == q.ndim
            and tuple(scale_f32.shape[:-1]) == tuple(q.shape[:-1])
            and scale_f32.shape[-1] == 1
        ) or (
            indices is not None and scale_f32.numel() == src_rows
        ) or (
            scale_f32.ndim == 1 and q.ndim == 2 and scale_f32.shape[0] == q.shape[0]
        ):
            scale_mode = 1
        elif group_size == 0 and indices is None and tuple(scale_f32.shape) == tuple(q.shape):
            scale_mode = 2
        else:
            raise ValueError(
                f"Incompatible scale shape {tuple(scale.shape)} for q shape {tuple(q.shape)} (group_size={group_size})"
            )

    out = torch.empty(out_shape, dtype=out_dtype, device=q.device)
    if rows == 0 or K == 0:
        return out
    rc = get_lib().krea2_gfx906_dequantize_int8(
        q.data_ptr(), scale_f32.data_ptr(), int(scale_mode),
        out.data_ptr(), DTYPE_TO_CODE[out_dtype],
        rows, K, int(group_size), idx_ptr, _stream(q.device),
    )
    _check(rc, "dequantize_int8")
    return out


def int8_gemm_hip(
    a_q: torch.Tensor,
    b_q: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.float16,
    bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    residual_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    if a_q.ndim != 2 or b_q.ndim != 2:
        raise ValueError(f"int8_gemm_hip expects 2D tensors, got {a_q.ndim}D and {b_q.ndim}D")
    a_q = _aligned(a_q.contiguous())
    b_q = _aligned(b_q.contiguous())
    M, K = a_q.shape
    N, K_b = b_q.shape
    if K != K_b:
        raise ValueError(f"Inner dimension mismatch: A has K={K}, B has K={K_b}")

    scale_a_f32 = scale_a.to(device=a_q.device, dtype=torch.float32).reshape(-1).contiguous()
    if M > 0 and scale_a_f32.numel() != M:
        raise ValueError(f"scale_a must have {M} elements, got {scale_a_f32.numel()}")
    scale_b_f32 = _aligned(scale_b.to(device=a_q.device, dtype=torch.float32).reshape(-1).contiguous())
    if N > 0 and scale_b_f32.numel() not in (1, N):
        raise ValueError(f"scale_b must have 1 or {N} elements, got {scale_b_f32.numel()}")
    scale_b_stride = 0 if scale_b_f32.numel() == 1 else 1

    if M == 0 or N == 0:
        return torch.empty((M, N), dtype=out_dtype, device=a_q.device)
    if K == 0:
        out_f = torch.zeros((M, N), dtype=torch.float32, device=a_q.device)
        if bias is not None:
            if bias.numel() != N:
                raise ValueError(f"bias must have {N} elements, got {bias.numel()}")
            out_f = out_f + bias.to(device=a_q.device, dtype=torch.float32).reshape(1, N)
        if residual is not None:
            if residual.numel() != M * N:
                raise ValueError(f"residual must have {M * N} elements, got {residual.numel()}")
            res_f = residual.to(device=a_q.device, dtype=torch.float32).reshape(M, N)
            if residual_scale is not None:
                if residual_scale.numel() not in (1, N):
                    raise ValueError(f"residual_scale must have 1 or {N} elements, got {residual_scale.numel()}")
                rs_f = residual_scale.to(device=a_q.device, dtype=torch.float32).reshape(1, -1)
                out_f = res_f + rs_f * out_f
            else:
                out_f = res_f + out_f
        return out_f.to(out_dtype)

    out = torch.empty((M, N), dtype=out_dtype, device=a_q.device)

    bias_ptr, bias_code = 0, 0
    if bias is not None:
        if bias.numel() != N:
            raise ValueError(f"bias must have {N} elements, got {bias.numel()}")
        bias = bias.to(device=a_q.device).reshape(-1).contiguous()
        bias_ptr = bias.data_ptr()
        bias_code = DTYPE_TO_CODE[bias.dtype]

    res_ptr, res_code = 0, 0
    if residual is not None:
        if residual.numel() != M * N:
            raise ValueError(f"residual must have {M * N} elements, got {residual.numel()}")
        residual = residual.to(device=a_q.device).reshape(M, N).contiguous()
        res_ptr = residual.data_ptr()
        res_code = DTYPE_TO_CODE[residual.dtype]

    rs_ptr, rs_code, rs_stride = 0, 0, 0
    if residual_scale is not None:
        if residual_scale.numel() not in (1, N):
            raise ValueError(f"residual_scale must have 1 or {N} elements, got {residual_scale.numel()}")
        residual_scale = residual_scale.to(device=a_q.device).reshape(-1).contiguous()
        rs_ptr = residual_scale.data_ptr()
        rs_code = DTYPE_TO_CODE[residual_scale.dtype]
        rs_stride = 0 if residual_scale.numel() == 1 else 1

    rc = get_lib().krea2_gfx906_int8_gemm(
        a_q.data_ptr(), b_q.data_ptr(), out.data_ptr(),
        scale_a_f32.data_ptr(), scale_b_f32.data_ptr(), scale_b_stride,
        bias_ptr, bias_code,
        res_ptr, res_code,
        rs_ptr, rs_code, rs_stride,
        M, N, K, DTYPE_TO_CODE[out_dtype],
        _stream(a_q.device),
    )
    _check(rc, "int8_gemm")
    return out


def flash_attn_fwd_hip(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    attn_mask: torch.Tensor | None = None,
    is_causal: bool = False,
    scale: float | None = None,
) -> torch.Tensor:
    q = _aligned(q.contiguous())
    k = _aligned(k.contiguous())
    v = _aligned(v.contiguous())
    B, H_q, L_q, D = q.shape
    _, H_kv, L_kv, _ = k.shape
    if D <= 0 or D > 128:
        raise ValueError(f"flash_attn_fwd_hip requires 0 < D <= 128, got D={D}")
    if scale is None:
        scale = D ** -0.5
    if B == 0 or H_q == 0 or L_q == 0:
        return torch.empty_like(q)
    if L_kv == 0:
        return torch.zeros_like(q)
    out = torch.empty_like(q)

    mask_ptr = 0
    mask_type = 0
    m_sb = m_sh = m_sq = m_skv = 0
    if attn_mask is not None:
        m = attn_mask.to(device=q.device)
        while m.ndim < 4:
            m = m.unsqueeze(0)
        m = m.contiguous()
        # Expand broadcast strides (dim==1 -> stride 0)
        sb = 0 if m.shape[0] == 1 else m.stride(0)
        sh = 0 if m.shape[1] == 1 else m.stride(1)
        sq = 0 if m.shape[2] == 1 else m.stride(2)
        skv = 0 if m.shape[3] == 1 else m.stride(3)
        m_sb, m_sh, m_sq, m_skv = int(sb), int(sh), int(sq), int(skv)
        mask_ptr = m.data_ptr()
        if m.dtype == torch.bool:
            mask_type = 1
        elif m.dtype == torch.float32:
            mask_type = 2
        elif m.dtype == torch.float16:
            mask_type = 3
        elif m.dtype == torch.bfloat16:
            mask_type = 4
        else:
            m = m.float().contiguous()
            mask_ptr = m.data_ptr()
            mask_type = 2

    rc = get_lib().krea2_gfx906_flash_attn_fwd(
        q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(),
        B, H_q, H_kv, L_q, L_kv, D,
        float(scale), DTYPE_TO_CODE[q.dtype], 1 if is_causal else 0,
        mask_ptr, mask_type,
        m_sb, m_sh, m_sq, m_skv,
        _stream(q.device),
    )
    _check(rc, "flash_attn_fwd")
    return out
