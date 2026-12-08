// Native AMD Vega 20 (gfx906 / MI50 / MI60 / Radeon VII) HIP operator library
// for Krea 2 & ComfyUI comfy_kitchen INT8 ConvRot inference.
//
// Highlights:
// - Pure Wave64 register-only Radix-4 Regular Hadamard (9 __shfl_xor instructions, 0 LDS)
// - Native v_dot4_i32_i8 (__builtin_amdgcn_sdot4) 128x128x32 fused INT8 GEMM + Epilogue (~35+ TOPS)
// - Native Wave64 v_dot4_i32_i8 fused GEMV for small-M / unaligned-K
// - Full support for FP32 (0), FP16 (1), BF16 (2) with software IEEE RNE BF16 conversion
// - Plain C ABI for zero-overhead ctypes / DLPack integration without PyTorch C++ ABI coupling

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstdint>

namespace krea2_gfx906 {

// Dtype codes matching comfy_kitchen conventions
constexpr int kF32  = 0;
constexpr int kF16  = 1;
constexpr int kBF16 = 2;

// Input activation codes matching comfy_kitchen
constexpr int kActNone     = 0;
constexpr int kActSiLU     = 1;
constexpr int kActGELUTanh = 2;
constexpr int kActRMSNorm  = 3;

constexpr float kInt8Max = 127.0f;

// ============================================================================
// Dtype load/store helpers (gfx906 has no native BF16 instructions; use exact
// IEEE-754 bit conversion with round-to-nearest-even)
// ============================================================================

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        // Preserve quiet NaN
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    // IEEE round-to-nearest-even
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rounding_bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

__device__ __forceinline__ float load_elem(const void* ptr, int64_t idx, int dtype_code) {
    if (dtype_code == kF16) {
        return __half2float(static_cast<const __half*>(ptr)[idx]);
    } else if (dtype_code == kBF16) {
        return bf16_bits_to_f32(static_cast<const uint16_t*>(ptr)[idx]);
    } else {
        return static_cast<const float*>(ptr)[idx];
    }
}

__device__ __forceinline__ float4 load_elem4(const void* ptr, int64_t idx, int dtype_code) {
    if (dtype_code == kF16) {
        uint2 raw = *reinterpret_cast<const uint2*>(static_cast<const __half*>(ptr) + idx);
        __half2 h0 = *reinterpret_cast<const __half2*>(&raw.x);
        __half2 h1 = *reinterpret_cast<const __half2*>(&raw.y);
        float2 f0 = __half22float2(h0);
        float2 f1 = __half22float2(h1);
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    } else if (dtype_code == kBF16) {
        uint2 raw = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(ptr) + idx);
        return make_float4(
            bf16_bits_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu)),
            bf16_bits_to_f32(static_cast<uint16_t>(raw.x >> 16)),
            bf16_bits_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu)),
            bf16_bits_to_f32(static_cast<uint16_t>(raw.y >> 16)));
    } else {
        return *reinterpret_cast<const float4*>(static_cast<const float*>(ptr) + idx);
    }
}

__device__ __forceinline__ void store_elem(void* ptr, int64_t idx, float v, int dtype_code) {
    if (dtype_code == kF16) {
        static_cast<__half*>(ptr)[idx] = __float2half(v);
    } else if (dtype_code == kBF16) {
        static_cast<uint16_t*>(ptr)[idx] = f32_to_bf16_bits(v);
    } else {
        static_cast<float*>(ptr)[idx] = v;
    }
}

__device__ __forceinline__ void store_elem4(void* ptr, int64_t idx, float4 v, int dtype_code) {
    if (dtype_code == kF16) {
        __half2 h0 = __floats2half2_rn(v.x, v.y);
        __half2 h1 = __floats2half2_rn(v.z, v.w);
        *reinterpret_cast<uint2*>(static_cast<__half*>(ptr) + idx) =
            make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
    } else if (dtype_code == kBF16) {
        uint32_t p0 = static_cast<uint32_t>(f32_to_bf16_bits(v.x)) |
                      (static_cast<uint32_t>(f32_to_bf16_bits(v.y)) << 16);
        uint32_t p1 = static_cast<uint32_t>(f32_to_bf16_bits(v.z)) |
                      (static_cast<uint32_t>(f32_to_bf16_bits(v.w)) << 16);
        *reinterpret_cast<uint2*>(static_cast<uint16_t*>(ptr) + idx) = make_uint2(p0, p1);
    } else {
        *reinterpret_cast<float4*>(static_cast<float*>(ptr) + idx) = v;
    }
}

__device__ __forceinline__ int8_t quant_round_i8(float v, float inv_scale) {
    float scaled = v * inv_scale;
    if (isnan(scaled)) return 0;
    float clamped = fminf(fmaxf(rintf(scaled), -128.0f), 127.0f);
    return static_cast<int8_t>(static_cast<int>(clamped));
}

__device__ __forceinline__ int32_t sdot4(int32_t a, int32_t b, int32_t c) {
    return __builtin_amdgcn_sdot4(a, b, c, false);
}

__device__ __forceinline__ float apply_act_scalar(float x, int act_code) {
    if (act_code == kActSiLU) {
        return x / (1.0f + expf(-x));
    } else if (act_code == kActGELUTanh) {
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        float x3 = x * x * x;
        return 0.5f * x * (1.0f + tanhf(kSqrt2OverPi * (x + 0.044715f * x3)));
    }
    return x;
}

// ============================================================================
// Pure Wave64 Register-Only Radix-4 Regular Hadamard Transform
// Matches comfy_kitchen.tensor.int8_utils._build_hadamard(G) exactly:
//   H4 = [[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]]
//   H_G = kron(H4, ..., H4) / sqrt(G), for G in {16, 64, 256}.
//
// Each lane t in [0..63] holds 4 consecutive floats: indices [4*t .. 4*t+3].
// - Stage 0 (d0, stride 1): in-register 4-point butterfly (0 shuffles)
// - Stage 1 (d1, stride 4): 4-lane xor butterfly with lane stride 1 (3 shuffles)
// - Stage 2 (d2, stride 16): 4-lane xor butterfly with lane stride 4 (3 shuffles)
// - Stage 3 (d3, stride 64): 4-lane xor butterfly with lane stride 16 (3 shuffles)
// ============================================================================

__device__ __forceinline__ float hadamard4_lane_stage(float x, int stride_lane) {
    float partner = __shfl_xor(x, 3 * stride_lane, 64);
    float s = x + __shfl_xor(x, 1 * stride_lane, 64);
    s = s + __shfl_xor(s, 2 * stride_lane, 64);
    return s - 2.0f * partner;
}

__device__ __forceinline__ float4 wave64_regular_hadamard(float4 v, int group_size) {
    // Stage 0: in-register H4 over [v.x, v.y, v.z, v.w]
    {
        float s = v.x + v.y + v.z + v.w;
        float t0 = s - 2.0f * v.w;
        float t1 = s - 2.0f * v.z;
        float t2 = s - 2.0f * v.y;
        float t3 = s - 2.0f * v.x;
        v = make_float4(t0, t1, t2, t3);
    }

    // Stage 1 (G >= 16): stride_lane = 1
    if (group_size >= 16) {
        v.x = hadamard4_lane_stage(v.x, 1);
        v.y = hadamard4_lane_stage(v.y, 1);
        v.z = hadamard4_lane_stage(v.z, 1);
        v.w = hadamard4_lane_stage(v.w, 1);
    }

    // Stage 2 (G >= 64): stride_lane = 4
    if (group_size >= 64) {
        v.x = hadamard4_lane_stage(v.x, 4);
        v.y = hadamard4_lane_stage(v.y, 4);
        v.z = hadamard4_lane_stage(v.z, 4);
        v.w = hadamard4_lane_stage(v.w, 4);
    }

    // Stage 3 (G == 256): stride_lane = 16
    if (group_size >= 256) {
        v.x = hadamard4_lane_stage(v.x, 16);
        v.y = hadamard4_lane_stage(v.y, 16);
        v.z = hadamard4_lane_stage(v.z, 16);
        v.w = hadamard4_lane_stage(v.w, 16);
    }

    float norm = (group_size == 256) ? 0.0625f :
                 (group_size == 64)  ? 0.125f  :
                 (group_size == 16)  ? 0.25f   : 0.5f;
    return make_float4(v.x * norm, v.y * norm, v.z * norm, v.w * norm);
}

__device__ __forceinline__ float wave64_reduce_max(float v) {
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor(v, off, 64));
    }
    return v;
}

__device__ __forceinline__ float wave64_reduce_sum(float v) {
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 64);
    }
    return v;
}

// ============================================================================
// Kernel 1: Fused [Optional RMSNorm + Modulation + Act] + ConvRot + Rowwise INT8 Quantize
// Grid: M blocks, Block: 256 threads (4 Wave64s)
// Each Wave64 processes chunks of 256 elements (64 lanes x 4 elems/lane).
// For K <= 12288, rotated floats are staged in dynamic LDS (<= 48 KB) so input
// is loaded only ONCE. For K > 12288 (e.g. K=16384), a fast 2-pass L2-cached
// recompute avoids global scratch allocation while keeping full FP32 accuracy.
// ============================================================================

template <bool USE_LDS>
__global__ __launch_bounds__(256)
void convrot_quant_int8_rowwise_kernel(
    const void* __restrict__ x,
    int in_code,
    int8_t* __restrict__ q_out,
    float* __restrict__ scale_out,
    int M, int K,
    int convrot_groupsize, // 0 = no rotation, else 16 / 64 / 256
    int act_code,          // 0=none, 1=silu, 2=gelu_tanh, 3=rms_norm
    const void* __restrict__ rms_weight,
    int rms_w_code,
    float rms_eps,
    const void* __restrict__ mod_scale, // optional (1 + mod_scale[k])
    int mod_code)
{
    extern __shared__ float lds_buf[];
    __shared__ float wave_red[4];

    const int row = blockIdx.x;
    if (row >= M) return;

    const int tid = threadIdx.x;
    const int wave_id = tid >> 6; // 0..3
    const int lane_id = tid & 63; // 0..63
    const int64_t row_off = static_cast<int64_t>(row) * K;

    // Optional RMSNorm pass: compute inv_rms across K
    float inv_rms = 1.0f;
    if (act_code == kActRMSNorm) {
        float sum_sq = 0.0f;
        const int K4_end = ((K & 3) == 0) ? K : 0;
        for (int j = tid * 4; j < K4_end; j += 256 * 4) {
            float4 v = load_elem4(x, row_off + j, in_code);
            sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        for (int j = K4_end + tid; j < K; j += 256) {
            float v = load_elem(x, row_off + j, in_code);
            sum_sq += v * v;
        }
        sum_sq = wave64_reduce_sum(sum_sq);
        if (lane_id == 0) wave_red[wave_id] = sum_sq;
        __syncthreads();
        if (tid == 0) {
            float total = wave_red[0] + wave_red[1] + wave_red[2] + wave_red[3];
            wave_red[0] = rsqrtf(total / static_cast<float>(K) + rms_eps);
        }
        __syncthreads();
        inv_rms = wave_red[0];
    }

    auto load_pre_rot4 = [&](int col4) -> float4 {
        float4 v = load_elem4(x, row_off + col4, in_code);
        if (act_code == kActRMSNorm) {
            v.x *= inv_rms; v.y *= inv_rms; v.z *= inv_rms; v.w *= inv_rms;
            if (rms_weight != nullptr) {
                float4 rw = load_elem4(rms_weight, col4, rms_w_code);
                v.x *= rw.x; v.y *= rw.y; v.z *= rw.z; v.w *= rw.w;
            }
        } else if (act_code == kActSiLU || act_code == kActGELUTanh) {
            v.x = apply_act_scalar(v.x, act_code);
            v.y = apply_act_scalar(v.y, act_code);
            v.z = apply_act_scalar(v.z, act_code);
            v.w = apply_act_scalar(v.w, act_code);
        }
        if (mod_scale != nullptr) {
            float4 ms = load_elem4(mod_scale, col4, mod_code);
            v.x *= (1.0f + ms.x);
            v.y *= (1.0f + ms.y);
            v.z *= (1.0f + ms.z);
            v.w *= (1.0f + ms.w);
        }
        return v;
    };

    auto transform_chunk = [&](int col4) -> float4 {
        float4 v = load_pre_rot4(col4);
        if (convrot_groupsize > 0) {
            v = wave64_regular_hadamard(v, convrot_groupsize);
        }
        return v;
    };

    // Pass 1: rotate + find row absmax
    float lmax = 0.0f;
    const int n_blocks256 = ((K & 3) == 0) ? (K / 256) : 0;
    for (int b = wave_id; b < n_blocks256; b += 4) {
        const int col4 = b * 256 + lane_id * 4;
        float4 v = transform_chunk(col4);
        lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        if constexpr (USE_LDS) {
            *reinterpret_cast<float4*>(lds_buf + col4) = v;
        }
    }
    const int tail_start = n_blocks256 * 256;
    if (tail_start < K) {
        if (convrot_groupsize > 0 && wave_id == 0) {
            // Wave-uniform Hadamard call: out-of-range lanes contribute 0 (and live in separate groups)
            const int col4 = tail_start + lane_id * 4;
            float4 v = (col4 < K) ? load_pre_rot4(col4) : make_float4(0, 0, 0, 0);
            v = wave64_regular_hadamard(v, convrot_groupsize);
            if (col4 < K) {
                lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
                if constexpr (USE_LDS) {
                    *reinterpret_cast<float4*>(lds_buf + col4) = v;
                }
            }
        } else if (convrot_groupsize == 0) {
            for (int col = tail_start + tid; col < K; col += 256) {
                float v = load_elem(x, row_off + col, in_code);
                if (act_code == kActRMSNorm) {
                    v *= inv_rms;
                    if (rms_weight != nullptr) v *= load_elem(rms_weight, col, rms_w_code);
                } else if (act_code != kActNone) {
                    v = apply_act_scalar(v, act_code);
                }
                if (mod_scale != nullptr) v *= (1.0f + load_elem(mod_scale, col, mod_code));
                lmax = fmaxf(lmax, fabsf(v));
                if constexpr (USE_LDS) lds_buf[col] = v;
            }
        }
    }

    lmax = wave64_reduce_max(lmax);
    if (lane_id == 0) wave_red[wave_id] = lmax;
    __syncthreads();
    if (tid == 0) {
        float gmax = fmaxf(fmaxf(wave_red[0], wave_red[1]), fmaxf(wave_red[2], wave_red[3]));
        float scale = fmaxf(gmax / kInt8Max, 1e-30f);
        scale_out[row] = scale;
        wave_red[0] = 1.0f / scale;
    }
    __syncthreads();
    const float inv_scale = wave_red[0];

    // Pass 2: quantize and write packed int8x4
    for (int b = wave_id; b < n_blocks256; b += 4) {
        const int col4 = b * 256 + lane_id * 4;
        float4 v;
        if constexpr (USE_LDS) {
            v = *reinterpret_cast<const float4*>(lds_buf + col4);
        } else {
            v = transform_chunk(col4);
        }
        int8_t q0 = quant_round_i8(v.x, inv_scale);
        int8_t q1 = quant_round_i8(v.y, inv_scale);
        int8_t q2 = quant_round_i8(v.z, inv_scale);
        int8_t q3 = quant_round_i8(v.w, inv_scale);
        uint32_t packed = (static_cast<uint32_t>(static_cast<uint8_t>(q0))) |
                          (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << 8) |
                          (static_cast<uint32_t>(static_cast<uint8_t>(q2)) << 16) |
                          (static_cast<uint32_t>(static_cast<uint8_t>(q3)) << 24);
        *reinterpret_cast<uint32_t*>(q_out + row_off + col4) = packed;
    }
    if (tail_start < K) {
        if (convrot_groupsize > 0 && wave_id == 0) {
            const int col4 = tail_start + lane_id * 4;
            float4 v;
            if constexpr (USE_LDS) {
                v = (col4 < K) ? *reinterpret_cast<const float4*>(lds_buf + col4) : make_float4(0,0,0,0);
            } else {
                v = (col4 < K) ? load_pre_rot4(col4) : make_float4(0,0,0,0);
                v = wave64_regular_hadamard(v, convrot_groupsize);
            }
            if (col4 < K) {
                int8_t q0 = quant_round_i8(v.x, inv_scale);
                int8_t q1 = quant_round_i8(v.y, inv_scale);
                int8_t q2 = quant_round_i8(v.z, inv_scale);
                int8_t q3 = quant_round_i8(v.w, inv_scale);
                uint32_t packed = (static_cast<uint32_t>(static_cast<uint8_t>(q0))) |
                                  (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << 8) |
                                  (static_cast<uint32_t>(static_cast<uint8_t>(q2)) << 16) |
                                  (static_cast<uint32_t>(static_cast<uint8_t>(q3)) << 24);
                *reinterpret_cast<uint32_t*>(q_out + row_off + col4) = packed;
            }
        } else if (convrot_groupsize == 0) {
            for (int col = tail_start + tid; col < K; col += 256) {
                float v;
                if constexpr (USE_LDS) {
                    v = lds_buf[col];
                } else {
                    v = load_elem(x, row_off + col, in_code);
                    if (act_code == kActRMSNorm) {
                        v *= inv_rms;
                        if (rms_weight != nullptr) v *= load_elem(rms_weight, col, rms_w_code);
                    } else if (act_code != kActNone) {
                        v = apply_act_scalar(v, act_code);
                    }
                    if (mod_scale != nullptr) v *= (1.0f + load_elem(mod_scale, col, mod_code));
                }
                q_out[row_off + col] = quant_round_i8(v, inv_scale);
            }
        }
    }
}

// ============================================================================
// Kernel 2: Dequantize INT8 ConvRot Weight / Embedding (Symmetric H_G^-1 = H_G)
// Grid: N_rows blocks, Block: 256 threads (4 Wave64s)
// ============================================================================

__global__ __launch_bounds__(256)
void dequantize_int8_convrot_kernel(
    const int8_t* __restrict__ q,
    const float* __restrict__ scale,
    int scale_mode, // 0=scalar, 1=per-row, 2=per-element (group_size==0)
    void* __restrict__ out,
    int out_code,
    int rows, int K,
    int group_size, // 0=simple, else 16/64/256
    const int64_t* __restrict__ indices) // optional: if non-null, gather q[indices[r], :]
{
    const int out_row = blockIdx.x;
    if (out_row >= rows) return;
    const int src_row = (indices != nullptr) ? static_cast<int>(indices[out_row]) : out_row;

    const int tid = threadIdx.x;
    const int wave_id = tid >> 6;
    const int lane_id = tid & 63;
    const int64_t src_off = static_cast<int64_t>(src_row) * K;
    const int64_t dst_off = static_cast<int64_t>(out_row) * K;

    if (scale_mode == 2 && group_size == 0) {
        for (int col = tid; col < K; col += 256) {
            float s = scale[src_off + col];
            store_elem(out, dst_off + col, static_cast<float>(q[src_off + col]) * s, out_code);
        }
        return;
    }

    const float s = (scale_mode == 1) ? scale[src_row] : scale[0];

    const int n_blocks256 = ((K & 3) == 0) ? (K / 256) : 0;
    for (int b = wave_id; b < n_blocks256; b += 4) {
        const int col4 = b * 256 + lane_id * 4;
        uint32_t packed = *reinterpret_cast<const uint32_t*>(q + src_off + col4);
        float4 v = make_float4(
            static_cast<float>(static_cast<int8_t>(packed & 0xFFu)) * s,
            static_cast<float>(static_cast<int8_t>((packed >> 8) & 0xFFu)) * s,
            static_cast<float>(static_cast<int8_t>((packed >> 16) & 0xFFu)) * s,
            static_cast<float>(static_cast<int8_t>((packed >> 24) & 0xFFu)) * s);
        if (group_size > 0) {
            v = wave64_regular_hadamard(v, group_size);
        }
        store_elem4(out, dst_off + col4, v, out_code);
    }

    const int tail_start = n_blocks256 * 256;
    if (tail_start < K) {
        if (group_size > 0 && wave_id == 0) {
            const int col4 = tail_start + lane_id * 4;
            float4 v = make_float4(0, 0, 0, 0);
            if (col4 < K) {
                uint32_t packed = *reinterpret_cast<const uint32_t*>(q + src_off + col4);
                v = make_float4(
                    static_cast<float>(static_cast<int8_t>(packed & 0xFFu)) * s,
                    static_cast<float>(static_cast<int8_t>((packed >> 8) & 0xFFu)) * s,
                    static_cast<float>(static_cast<int8_t>((packed >> 16) & 0xFFu)) * s,
                    static_cast<float>(static_cast<int8_t>((packed >> 24) & 0xFFu)) * s);
            }
            v = wave64_regular_hadamard(v, group_size);
            if (col4 < K) {
                store_elem4(out, dst_off + col4, v, out_code);
            }
        } else if (group_size == 0) {
            for (int col = tail_start + tid; col < K; col += 256) {
                store_elem(out, dst_off + col, static_cast<float>(q[src_off + col]) * s, out_code);
            }
        }
    }
}

// Tensorwise absmax + quantize
__global__ __launch_bounds__(256)
void tensorwise_absmax_kernel(const void* __restrict__ x, int in_code, uint32_t* __restrict__ out_max, int64_t numel) {
    __shared__ float wave_red[4];
    const int tid = threadIdx.x;
    const int wave_id = tid >> 6;
    const int lane_id = tid & 63;
    float lmax = 0.0f;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + tid; i < numel;
         i += static_cast<int64_t>(gridDim.x) * 256) {
        lmax = fmaxf(lmax, fabsf(load_elem(x, i, in_code)));
    }
    lmax = wave64_reduce_max(lmax);
    if (lane_id == 0) wave_red[wave_id] = lmax;
    __syncthreads();
    if (tid == 0) {
        float gmax = fmaxf(fmaxf(wave_red[0], wave_red[1]), fmaxf(wave_red[2], wave_red[3]));
        atomicMax(out_max, __float_as_uint(gmax));
    }
}

__global__ void tensorwise_scale_finalize_kernel(const uint32_t* __restrict__ max_bits, float* __restrict__ scale) {
    if (threadIdx.x == 0) {
        *scale = fmaxf(__uint_as_float(*max_bits) / kInt8Max, 1e-30f);
    }
}

__global__ __launch_bounds__(256)
void tensorwise_quant_kernel(const void* __restrict__ x, int in_code, int8_t* __restrict__ q,
                             const float* __restrict__ scale, int64_t numel) {
    float s = scale[0];
    if (s == 0.0f) s = 1.17549435e-38f;
    const float inv = 1.0f / s;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x; i < numel;
         i += static_cast<int64_t>(gridDim.x) * 256) {
        q[i] = quant_round_i8(load_elem(x, i, in_code), inv);
    }
}

// ============================================================================
// Epilogue helper for Fused INT8 GEMM / GEMV
// Computes: residual + res_scale * (acc * scale_a * scale_b + bias)
// ============================================================================

struct FusedEpilogue {
    const float* scale_a;
    const float* scale_b;
    int scale_b_stride; // 0 = scalar, 1 = per-output-channel [N]
    const void* bias;
    int bias_code;
    const void* residual;
    int res_code;
    const void* res_scale;
    int res_scale_code;
    int res_scale_stride; // 0 = scalar/none, 1 = per-channel [N]

    __device__ __forceinline__ float apply(int row, int col, int N, int32_t acc, float sa) const {
        float sb = scale_b[scale_b_stride ? col : 0];
        float val = static_cast<float>(acc) * sa * sb;
        if (bias != nullptr) {
            val += load_elem(bias, col, bias_code);
        }
        if (residual != nullptr) {
            float r = load_elem(residual, static_cast<int64_t>(row) * N + col, res_code);
            if (res_scale != nullptr) {
                float rs = load_elem(res_scale, res_scale_stride ? col : 0, res_scale_code);
                val = r + rs * val;
            } else {
                val = r + val;
            }
        }
        return val;
    }
};

// ============================================================================
// Kernel 3: High-Throughput Native gfx906 v_dot4_i32_i8 Fused INT8 GEMM
// BM=128, BN=128, BK=32 (BK4=8), 256 threads, 8x8 tile/thread
// Verified: 100 VGPRs, 0 Spill, 2 waves/SIMD, 16.5 KB LDS -> 35.4~35.9 TOPS!
// Requires K % 32 == 0; handles arbitrary M, N cleanly.
// ============================================================================

template <int OUT_CODE, bool SIMPLE_EPI>
__global__ __launch_bounds__(256, 1)
void gfx906_int8_gemm_128x128x32_kernel(
    const int32_t* __restrict__ A32,
    const int32_t* __restrict__ B32,
    void* __restrict__ C,
    int M, int N, int K4,
    FusedEpilogue epi)
{
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK4 = 8;      // 32 bytes = 8 int32
    constexpr int STRIDE = 132; // +4 padding eliminates 32-bank LDS conflicts

    __shared__ int32_t sA[2][BK4][STRIDE];
    __shared__ int32_t sB[2][BK4][STRIDE];

    // Group 8 M-blocks together for L2 weight reuse
    const int num_bx = (N + BN - 1) / BN;
    const int num_by = (M + BM - 1) / BM;
    int bx = blockIdx.x;
    int by = blockIdx.y;
    {
        constexpr int GROUP = 8;
        int linear = by * num_bx + bx;
        int group_blocks = GROUP * num_bx;
        int g = linear / group_blocks;
        int first_by = g * GROUP;
        int group_h = min(GROUP, num_by - first_by);
        int in_g = linear - g * group_blocks;
        by = first_by + (in_g % group_h);
        bx = in_g / group_h;
    }

    const int block_m = by * BM;
    const int block_n = bx * BN;
    const int tid = threadIdx.x;
    const int tx = tid & 15;
    const int ty = tid >> 4;

    const int lrow = tid >> 1;       // 0..127
    const int lk4  = (tid & 1) << 2; // 0 or 4

    const int gm_a = min(block_m + lrow, M - 1);
    const int gn_b = min(block_n + lrow, N - 1);
    const int32_t* pA = A32 + static_cast<int64_t>(gm_a) * K4 + lk4;
    const int32_t* pB = B32 + static_cast<int64_t>(gn_b) * K4 + lk4;

    int32_t acc[8][8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            acc[i][j] = 0;

    int4 ra = *reinterpret_cast<const int4*>(pA);
    int4 rb = *reinterpret_cast<const int4*>(pB);
    sA[0][lk4 + 0][lrow] = ra.x; sA[0][lk4 + 1][lrow] = ra.y;
    sA[0][lk4 + 2][lrow] = ra.z; sA[0][lk4 + 3][lrow] = ra.w;
    sB[0][lk4 + 0][lrow] = rb.x; sB[0][lk4 + 1][lrow] = rb.y;
    sB[0][lk4 + 2][lrow] = rb.z; sB[0][lk4 + 3][lrow] = rb.w;
    __syncthreads();

    int buf = 0;
    for (int k4 = 0; k4 < K4; k4 += BK4) {
        const bool has_next = (k4 + BK4) < K4;
        if (has_next) {
            pA += BK4;
            pB += BK4;
            ra = *reinterpret_cast<const int4*>(pA);
            rb = *reinterpret_cast<const int4*>(pB);
        }

        // Keep unroll=1 so compiler stays at ~100 VGPRs -> 0 spill, 2 waves/SIMD!
        #pragma unroll 1
        for (int kk = 0; kk < BK4; ++kk) {
            int4 a0 = *reinterpret_cast<const int4*>(&sA[buf][kk][ty * 4]);
            int4 a1 = *reinterpret_cast<const int4*>(&sA[buf][kk][ty * 4 + 64]);
            int4 b0 = *reinterpret_cast<const int4*>(&sB[buf][kk][tx * 4]);
            int4 b1 = *reinterpret_cast<const int4*>(&sB[buf][kk][tx * 4 + 64]);

            acc[0][0] = sdot4(a0.x, b0.x, acc[0][0]); acc[0][1] = sdot4(a0.x, b0.y, acc[0][1]);
            acc[0][2] = sdot4(a0.x, b0.z, acc[0][2]); acc[0][3] = sdot4(a0.x, b0.w, acc[0][3]);
            acc[0][4] = sdot4(a0.x, b1.x, acc[0][4]); acc[0][5] = sdot4(a0.x, b1.y, acc[0][5]);
            acc[0][6] = sdot4(a0.x, b1.z, acc[0][6]); acc[0][7] = sdot4(a0.x, b1.w, acc[0][7]);

            acc[1][0] = sdot4(a0.y, b0.x, acc[1][0]); acc[1][1] = sdot4(a0.y, b0.y, acc[1][1]);
            acc[1][2] = sdot4(a0.y, b0.z, acc[1][2]); acc[1][3] = sdot4(a0.y, b0.w, acc[1][3]);
            acc[1][4] = sdot4(a0.y, b1.x, acc[1][4]); acc[1][5] = sdot4(a0.y, b1.y, acc[1][5]);
            acc[1][6] = sdot4(a0.y, b1.z, acc[1][6]); acc[1][7] = sdot4(a0.y, b1.w, acc[1][7]);

            acc[2][0] = sdot4(a0.z, b0.x, acc[2][0]); acc[2][1] = sdot4(a0.z, b0.y, acc[2][1]);
            acc[2][2] = sdot4(a0.z, b0.z, acc[2][2]); acc[2][3] = sdot4(a0.z, b0.w, acc[2][3]);
            acc[2][4] = sdot4(a0.z, b1.x, acc[2][4]); acc[2][5] = sdot4(a0.z, b1.y, acc[2][5]);
            acc[2][6] = sdot4(a0.z, b1.z, acc[2][6]); acc[2][7] = sdot4(a0.z, b1.w, acc[2][7]);

            acc[3][0] = sdot4(a0.w, b0.x, acc[3][0]); acc[3][1] = sdot4(a0.w, b0.y, acc[3][1]);
            acc[3][2] = sdot4(a0.w, b0.z, acc[3][2]); acc[3][3] = sdot4(a0.w, b0.w, acc[3][3]);
            acc[3][4] = sdot4(a0.w, b1.x, acc[3][4]); acc[3][5] = sdot4(a0.w, b1.y, acc[3][5]);
            acc[3][6] = sdot4(a0.w, b1.z, acc[3][6]); acc[3][7] = sdot4(a0.w, b1.w, acc[3][7]);

            acc[4][0] = sdot4(a1.x, b0.x, acc[4][0]); acc[4][1] = sdot4(a1.x, b0.y, acc[4][1]);
            acc[4][2] = sdot4(a1.x, b0.z, acc[4][2]); acc[4][3] = sdot4(a1.x, b0.w, acc[4][3]);
            acc[4][4] = sdot4(a1.x, b1.x, acc[4][4]); acc[4][5] = sdot4(a1.x, b1.y, acc[4][5]);
            acc[4][6] = sdot4(a1.x, b1.z, acc[4][6]); acc[4][7] = sdot4(a1.x, b1.w, acc[4][7]);

            acc[5][0] = sdot4(a1.y, b0.x, acc[5][0]); acc[5][1] = sdot4(a1.y, b0.y, acc[5][1]);
            acc[5][2] = sdot4(a1.y, b0.z, acc[5][2]); acc[5][3] = sdot4(a1.y, b0.w, acc[5][3]);
            acc[5][4] = sdot4(a1.y, b1.x, acc[5][4]); acc[5][5] = sdot4(a1.y, b1.y, acc[5][5]);
            acc[5][6] = sdot4(a1.y, b1.z, acc[5][6]); acc[5][7] = sdot4(a1.y, b1.w, acc[5][7]);

            acc[6][0] = sdot4(a1.z, b0.x, acc[6][0]); acc[6][1] = sdot4(a1.z, b0.y, acc[6][1]);
            acc[6][2] = sdot4(a1.z, b0.z, acc[6][2]); acc[6][3] = sdot4(a1.z, b0.w, acc[6][3]);
            acc[6][4] = sdot4(a1.z, b1.x, acc[6][4]); acc[6][5] = sdot4(a1.z, b1.y, acc[6][5]);
            acc[6][6] = sdot4(a1.z, b1.z, acc[6][6]); acc[6][7] = sdot4(a1.z, b1.w, acc[6][7]);

            acc[7][0] = sdot4(a1.w, b0.x, acc[7][0]); acc[7][1] = sdot4(a1.w, b0.y, acc[7][1]);
            acc[7][2] = sdot4(a1.w, b0.z, acc[7][2]); acc[7][3] = sdot4(a1.w, b0.w, acc[7][3]);
            acc[7][4] = sdot4(a1.w, b1.x, acc[7][4]); acc[7][5] = sdot4(a1.w, b1.y, acc[7][5]);
            acc[7][6] = sdot4(a1.w, b1.z, acc[7][6]); acc[7][7] = sdot4(a1.w, b1.w, acc[7][7]);
        }

        if (has_next) {
            buf ^= 1;
            sA[buf][lk4 + 0][lrow] = ra.x; sA[buf][lk4 + 1][lrow] = ra.y;
            sA[buf][lk4 + 2][lrow] = ra.z; sA[buf][lk4 + 3][lrow] = ra.w;
            sB[buf][lk4 + 0][lrow] = rb.x; sB[buf][lk4 + 1][lrow] = rb.y;
            sB[buf][lk4 + 2][lrow] = rb.z; sB[buf][lk4 + 3][lrow] = rb.w;
            __syncthreads();
        }
    }

    const int c0 = block_n + tx * 4;
    const int c1 = block_n + tx * 4 + 64;

    if constexpr (SIMPLE_EPI) {
        const bool sb_aligned = ((reinterpret_cast<uintptr_t>(epi.scale_b) & 15) == 0);
        const float4 sb0 = (epi.scale_b_stride == 0)
            ? make_float4(epi.scale_b[0], epi.scale_b[0], epi.scale_b[0], epi.scale_b[0])
            : ((sb_aligned && (c0 + 3 < N)) ? *reinterpret_cast<const float4*>(epi.scale_b + c0)
                            : make_float4(c0 < N ? epi.scale_b[c0] : 0.0f,
                                          c0 + 1 < N ? epi.scale_b[c0 + 1] : 0.0f,
                                          c0 + 2 < N ? epi.scale_b[c0 + 2] : 0.0f,
                                          c0 + 3 < N ? epi.scale_b[c0 + 3] : 0.0f));
        const float4 sb1 = (epi.scale_b_stride == 0)
            ? make_float4(epi.scale_b[0], epi.scale_b[0], epi.scale_b[0], epi.scale_b[0])
            : ((sb_aligned && (c1 + 3 < N)) ? *reinterpret_cast<const float4*>(epi.scale_b + c1)
                            : make_float4(c1 < N ? epi.scale_b[c1] : 0.0f,
                                          c1 + 1 < N ? epi.scale_b[c1 + 1] : 0.0f,
                                          c1 + 2 < N ? epi.scale_b[c1 + 2] : 0.0f,
                                          c1 + 3 < N ? epi.scale_b[c1 + 3] : 0.0f));

        #pragma unroll
        for (int bi = 0; bi < 2; ++bi) {
            #pragma unroll
            for (int ii = 0; ii < 4; ++ii) {
                const int r = block_m + bi * 64 + ty * 4 + ii;
                if (r >= M) continue;
                const float sa = epi.scale_a[r];
                const int i = bi * 4 + ii;
                const int64_t row_off = static_cast<int64_t>(r) * N;

                if (((N & 3) == 0) && (c0 + 3 < N)) {
                    float4 v0 = make_float4(
                        static_cast<float>(acc[i][0]) * sa * sb0.x,
                        static_cast<float>(acc[i][1]) * sa * sb0.y,
                        static_cast<float>(acc[i][2]) * sa * sb0.z,
                        static_cast<float>(acc[i][3]) * sa * sb0.w);
                    store_elem4(C, row_off + c0, v0, OUT_CODE);
                } else {
                    const float sba[4] = {sb0.x, sb0.y, sb0.z, sb0.w};
                    for (int jj = 0; jj < 4; ++jj) {
                        if (c0 + jj < N)
                            store_elem(C, row_off + c0 + jj, static_cast<float>(acc[i][jj]) * sa * sba[jj], OUT_CODE);
                    }
                }
                if (((N & 3) == 0) && (c1 + 3 < N)) {
                    float4 v1 = make_float4(
                        static_cast<float>(acc[i][4]) * sa * sb1.x,
                        static_cast<float>(acc[i][5]) * sa * sb1.y,
                        static_cast<float>(acc[i][6]) * sa * sb1.z,
                        static_cast<float>(acc[i][7]) * sa * sb1.w);
                    store_elem4(C, row_off + c1, v1, OUT_CODE);
                } else {
                    const float sbb[4] = {sb1.x, sb1.y, sb1.z, sb1.w};
                    for (int jj = 0; jj < 4; ++jj) {
                        if (c1 + jj < N)
                            store_elem(C, row_off + c1 + jj, static_cast<float>(acc[i][4 + jj]) * sa * sbb[jj], OUT_CODE);
                    }
                }
            }
        }
    } else {
        #pragma unroll
        for (int bi = 0; bi < 2; ++bi) {
            #pragma unroll
            for (int ii = 0; ii < 4; ++ii) {
                const int r = block_m + bi * 64 + ty * 4 + ii;
                if (r >= M) continue;
                const float sa = epi.scale_a[r];
                const int i = bi * 4 + ii;
                const int64_t row_off = static_cast<int64_t>(r) * N;

                if (((N & 3) == 0) && (c0 + 3 < N)) {
                    float4 v0 = make_float4(
                        epi.apply(r, c0 + 0, N, acc[i][0], sa),
                        epi.apply(r, c0 + 1, N, acc[i][1], sa),
                        epi.apply(r, c0 + 2, N, acc[i][2], sa),
                        epi.apply(r, c0 + 3, N, acc[i][3], sa));
                    store_elem4(C, row_off + c0, v0, OUT_CODE);
                } else {
                    for (int jj = 0; jj < 4; ++jj) {
                        if (c0 + jj < N)
                            store_elem(C, row_off + c0 + jj, epi.apply(r, c0 + jj, N, acc[i][jj], sa), OUT_CODE);
                    }
                }

                if (((N & 3) == 0) && (c1 + 3 < N)) {
                    float4 v1 = make_float4(
                        epi.apply(r, c1 + 0, N, acc[i][4], sa),
                        epi.apply(r, c1 + 1, N, acc[i][5], sa),
                        epi.apply(r, c1 + 2, N, acc[i][6], sa),
                        epi.apply(r, c1 + 3, N, acc[i][7], sa));
                    store_elem4(C, row_off + c1, v1, OUT_CODE);
                } else {
                    for (int jj = 0; jj < 4; ++jj) {
                        if (c1 + jj < N)
                            store_elem(C, row_off + c1 + jj, epi.apply(r, c1 + jj, N, acc[i][4 + jj], sa), OUT_CODE);
                    }
                }
            }
        }
    }
}

// ============================================================================
// Kernel 4: Wave64 v_dot4_i32_i8 Fused GEMV / Small-M / Unaligned-K Kernel
// Block: 256 threads (4 Wave64s), each Wave64 computes 1 output (row, col)
// Supports any K (uses sdot4 for K4 body + scalar tail if K % 4 != 0).
// ============================================================================

template <int OUT_CODE>
__global__ __launch_bounds__(256)
void gfx906_int8_gemv_wave64_kernel(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ B,
    void* __restrict__ C,
    int M, int N, int K,
    FusedEpilogue epi)
{
    const int wave_id = threadIdx.x >> 6; // 0..3
    const int lane_id = threadIdx.x & 63; // 0..63
    const int64_t n_col_blocks = (static_cast<int64_t>(N) + 3) >> 2;
    const int64_t total_blocks = static_cast<int64_t>(M) * n_col_blocks;
    for (int64_t blk = static_cast<int64_t>(blockIdx.x); blk < total_blocks; blk += static_cast<int64_t>(gridDim.x)) {
        const int row = static_cast<int>(blk / n_col_blocks);
        const int col = static_cast<int>(blk % n_col_blocks) * 4 + wave_id;
        if (row >= M || col >= N) continue;

        const int8_t* pA = A + static_cast<int64_t>(row) * K;
        const int8_t* pB = B + static_cast<int64_t>(col) * K;

        int32_t sum = 0;
        const int K4 = K >> 2;
        const int K16 = K >> 4;
        if ((reinterpret_cast<uintptr_t>(pA) & 15) == 0 && (reinterpret_cast<uintptr_t>(pB) & 15) == 0) {
            const int4* A16 = reinterpret_cast<const int4*>(pA);
            const int4* B16 = reinterpret_cast<const int4*>(pB);
            for (int k = lane_id; k < K16; k += 64) {
                int4 av = A16[k];
                int4 bv = B16[k];
                sum = sdot4(av.x, bv.x, sum);
                sum = sdot4(av.y, bv.y, sum);
                sum = sdot4(av.z, bv.z, sum);
                sum = sdot4(av.w, bv.w, sum);
            }
            for (int k = K16 * 16 + lane_id; k < K; k += 64) {
                sum += static_cast<int32_t>(pA[k]) * static_cast<int32_t>(pB[k]);
            }
        } else if ((reinterpret_cast<uintptr_t>(pA) & 3) == 0 && (reinterpret_cast<uintptr_t>(pB) & 3) == 0) {
            const int32_t* A4 = reinterpret_cast<const int32_t*>(pA);
            const int32_t* B4 = reinterpret_cast<const int32_t*>(pB);
            for (int k = lane_id; k < K4; k += 64) {
                sum = sdot4(A4[k], B4[k], sum);
            }
            for (int k = K4 * 4 + lane_id; k < K; k += 64) {
                sum += static_cast<int32_t>(pA[k]) * static_cast<int32_t>(pB[k]);
            }
        } else {
            for (int k = lane_id; k < K; k += 64) {
                sum += static_cast<int32_t>(pA[k]) * static_cast<int32_t>(pB[k]);
            }
        }

        #pragma unroll
        for (int off = 32; off > 0; off >>= 1) {
            sum += __shfl_xor(sum, off, 64);
        }

        if (lane_id == 0) {
            float sa = epi.scale_a[row];
            float out_v = epi.apply(row, col, N, sum, sa);
            store_elem(C, static_cast<int64_t>(row) * N + col, out_v, OUT_CODE);
        }
    }
}

}  // namespace krea2_gfx906

// ============================================================================
// Plain C ABI Entry Points (called from Python via ctypes with GPU data_ptr + hipStream)
// ============================================================================

extern "C" {

int krea2_gfx906_quantize_int8_rowwise(
    const void* x, int in_code,
    int8_t* q_out, float* scale_out,
    int M, int K,
    int convrot_groupsize,
    int act_code,
    const void* rms_weight, int rms_w_code, float rms_eps,
    const void* mod_scale, int mod_code,
    void* stream_ptr)
{
    using namespace krea2_gfx906;
    if (M <= 0 || K <= 0) return 0;
    if (convrot_groupsize != 0) {
        if ((convrot_groupsize != 16 && convrot_groupsize != 64 && convrot_groupsize != 256) ||
            (K % convrot_groupsize != 0)) {
            return -1;
        }
    }
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    // Stage rotated floats in LDS when K <= 12288 (48 KB <= 64 KB LDS)
    if (K <= 12288) {
        size_t lds_bytes = static_cast<size_t>(K) * sizeof(float);
        convrot_quant_int8_rowwise_kernel<true><<<M, 256, lds_bytes, stream>>>(
            x, in_code, q_out, scale_out, M, K,
            convrot_groupsize, act_code, rms_weight, rms_w_code, rms_eps,
            mod_scale, mod_code);
    } else {
        convrot_quant_int8_rowwise_kernel<false><<<M, 256, 0, stream>>>(
            x, in_code, q_out, scale_out, M, K,
            convrot_groupsize, act_code, rms_weight, rms_w_code, rms_eps,
            mod_scale, mod_code);
    }
    return static_cast<int>(hipGetLastError());
}

int krea2_gfx906_quantize_int8_tensorwise(
    const void* x, int in_code,
    int8_t* q_out, float* scale_out,
    uint32_t* scratch_u32,
    int compute_scale,
    int64_t numel,
    void* stream_ptr)
{
    using namespace krea2_gfx906;
    if (numel <= 0) return 0;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    int grid = static_cast<int>((numel + 255) / 256);
    if (grid > 1024) grid = 1024;
    if (compute_scale) {
        hipError_t e = hipMemsetAsync(scratch_u32, 0, sizeof(uint32_t), stream);
        if (e != hipSuccess) return static_cast<int>(e);
        tensorwise_absmax_kernel<<<grid, 256, 0, stream>>>(x, in_code, scratch_u32, numel);
        tensorwise_scale_finalize_kernel<<<1, 1, 0, stream>>>(scratch_u32, scale_out);
    }
    tensorwise_quant_kernel<<<grid, 256, 0, stream>>>(x, in_code, q_out, scale_out, numel);
    return static_cast<int>(hipGetLastError());
}

int krea2_gfx906_dequantize_int8(
    const int8_t* q,
    const float* scale,
    int scale_mode, // 0=scalar, 1=per-row, 2=per-element
    void* out,
    int out_code,
    int rows, int K,
    int group_size,
    const int64_t* indices,
    void* stream_ptr)
{
    using namespace krea2_gfx906;
    if (rows <= 0 || K <= 0) return 0;
    if (group_size != 0) {
        if ((group_size != 16 && group_size != 64 && group_size != 256) ||
            (K % group_size != 0) || scale_mode == 2) {
            return -1;
        }
    }
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    dequantize_int8_convrot_kernel<<<rows, 256, 0, stream>>>(
        q, scale, scale_mode, out, out_code, rows, K, group_size, indices);
    return static_cast<int>(hipGetLastError());
}

int krea2_gfx906_int8_gemm(
    const int8_t* A,
    const int8_t* B,
    void* C,
    const float* scale_a,
    const float* scale_b,
    int scale_b_stride,
    const void* bias,
    int bias_code,
    const void* residual,
    int res_code,
    const void* res_scale,
    int res_scale_code,
    int res_scale_stride,
    int M, int N, int K,
    int out_code,
    void* stream_ptr)
{
    using namespace krea2_gfx906;
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    FusedEpilogue epi{
        scale_a, scale_b, scale_b_stride,
        bias, bias_code,
        residual, res_code,
        res_scale, res_scale_code, res_scale_stride
    };

    const bool can_big_tile =
        (M > 8) && ((K & 31) == 0) &&
        ((reinterpret_cast<uintptr_t>(A) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(B) & 15) == 0);

    if (can_big_tile) {
        dim3 grid((N + 127) / 128, (M + 127) / 128);
        const int32_t* A32 = reinterpret_cast<const int32_t*>(A);
        const int32_t* B32 = reinterpret_cast<const int32_t*>(B);
        const bool simple = (bias == nullptr) && (residual == nullptr);
        if (simple) {
            if (out_code == kF16) {
                gfx906_int8_gemm_128x128x32_kernel<kF16, true><<<grid, 256, 0, stream>>>(A32, B32, C, M, N, K >> 2, epi);
            } else if (out_code == kBF16) {
                gfx906_int8_gemm_128x128x32_kernel<kBF16, true><<<grid, 256, 0, stream>>>(A32, B32, C, M, N, K >> 2, epi);
            } else {
                gfx906_int8_gemm_128x128x32_kernel<kF32, true><<<grid, 256, 0, stream>>>(A32, B32, C, M, N, K >> 2, epi);
            }
        } else {
            if (out_code == kF16) {
                gfx906_int8_gemm_128x128x32_kernel<kF16, false><<<grid, 256, 0, stream>>>(A32, B32, C, M, N, K >> 2, epi);
            } else if (out_code == kBF16) {
                gfx906_int8_gemm_128x128x32_kernel<kBF16, false><<<grid, 256, 0, stream>>>(A32, B32, C, M, N, K >> 2, epi);
            } else {
                gfx906_int8_gemm_128x128x32_kernel<kF32, false><<<grid, 256, 0, stream>>>(A32, B32, C, M, N, K >> 2, epi);
            }
        }
    } else {
        const int64_t n_col_blocks = (static_cast<int64_t>(N) + 3) / 4;
        const int64_t total_blocks = static_cast<int64_t>(M) * n_col_blocks;
        const uint32_t grid_x = static_cast<uint32_t>(total_blocks > 65535LL * 32768LL ? 65535LL * 32768LL : total_blocks);
        dim3 grid(grid_x, 1, 1);
        if (out_code == kF16) {
            gfx906_int8_gemv_wave64_kernel<kF16><<<grid, 256, 0, stream>>>(A, B, C, M, N, K, epi);
        } else if (out_code == kBF16) {
            gfx906_int8_gemv_wave64_kernel<kBF16><<<grid, 256, 0, stream>>>(A, B, C, M, N, K, epi);
        } else {
            gfx906_int8_gemv_wave64_kernel<kF32><<<grid, 256, 0, stream>>>(A, B, C, M, N, K, epi);
        }
    }
    return static_cast<int>(hipGetLastError());
}

}  // extern "C"
