// Native AMD Vega 20 (gfx906 / MI50) High-Throughput Wave64 FlashAttention-2
// Zero-Bank-Conflict Transposed LDS + 28 KiB LDS (2 blocks/CU = 8 waves/CU)
// + Register-Only Online Softmax (eliminates S-matrix LDS roundtrip!)
//
// Tile: Br = 64 Q-rows, Bc = 32 KV-cols, padded D = 128
// Block: 256 threads (16x16: ty=tid>>4 owns 4 Q-rows, tx=tid&15)
//   - Phase 1 (Q @ K^T): split-K across tx>>3 (2 halves), tx&7 owns 4 K-cols -> 4x4 fdot2 outer product!
//   - Phase 2 (Online Softmax): 8-lane xor-reduce in registers, m_i/l_i/alpha stay in VGPRs, writes only 4 KB sP!
//   - Phase 3 (O += P @ V): tx owns 8 D-cols -> 4x8 fdot2 outer product (32 fdot2 per 3 ds_read_b128!)
//   - Total LDS: 16 KB (sQ) + 8 KB (sK/sV union) + 4 KB (sP) = 28,672 B -> 2 workgroups/CU!

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstdint>

namespace krea2_gfx906_fa {

constexpr int kF32  = 0;
constexpr int kF16  = 1;
constexpr int kBF16 = 2;

constexpr int kMaskNone = 0;
constexpr int kMaskBool = 1;
constexpr int kMaskF32  = 2;
constexpr int kMaskF16  = 3;
constexpr int kMaskBF16 = 4;

typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float fdot2(f16x2 a, f16x2 b, float c) {
    return __builtin_amdgcn_fdot2(a, b, c, false);
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

__device__ __forceinline__ _Float16 load_f16(const void* ptr, int64_t idx, int dtype) {
    if (dtype == kF16) return static_cast<const _Float16*>(ptr)[idx];
    if (dtype == kBF16) return static_cast<_Float16>(bf16_to_f32(static_cast<const uint16_t*>(ptr)[idx]));
    return static_cast<_Float16>(static_cast<const float*>(ptr)[idx]);
}

__device__ __forceinline__ float load_f32(const void* ptr, int64_t idx, int dtype) {
    if (dtype == kF16) return __half2float(static_cast<const __half*>(ptr)[idx]);
    if (dtype == kBF16) return bf16_to_f32(static_cast<const uint16_t*>(ptr)[idx]);
    return static_cast<const float*>(ptr)[idx];
}

__device__ __forceinline__ void store_f32(void* ptr, int64_t idx, float v, int dtype) {
    if (dtype == kF16) static_cast<__half*>(ptr)[idx] = __float2half(v);
    else if (dtype == kBF16) static_cast<uint16_t*>(ptr)[idx] = f32_to_bf16(v);
    else static_cast<float*>(ptr)[idx] = v;
}

__device__ __forceinline__ float load_mask_bias(
    const void* mask, int mask_type,
    int b, int h, int q_idx, int kv_idx,
    int64_t sb, int64_t sh, int64_t sq, int64_t skv)
{
    if (mask_type == kMaskNone || mask == nullptr) return 0.0f;
    const int64_t off = b * sb + h * sh + q_idx * sq + kv_idx * skv;
    if (mask_type == kMaskBool) {
        return static_cast<const uint8_t*>(mask)[off] ? 0.0f : -INFINITY;
    } else if (mask_type == kMaskF32) {
        return static_cast<const float*>(mask)[off];
    } else if (mask_type == kMaskF16) {
        return __half2float(static_cast<const __half*>(mask)[off]);
    } else if (mask_type == kMaskBF16) {
        return bf16_to_f32(static_cast<const uint16_t*>(mask)[off]);
    }
    return 0.0f;
}

template <int DTYPE>
__device__ __forceinline__ void load_q_transposed(
    const void* __restrict__ Q, int64_t head_off, int q_start, int L_q, int D,
    f16x2 sQ[64][64], int tid)
{
    const int r = tid >> 2;
    const int k0 = (tid & 3) * 16;
    const int d0 = k0 * 2;
    const int g_row = q_start + r;
    f16x2 tmp[16];
    if (g_row < L_q) {
        const int64_t off = head_off + static_cast<int64_t>(g_row) * D;
        if constexpr (DTYPE == kF16) {
            if (((reinterpret_cast<uintptr_t>(Q) & 15) == 0) && ((D & 7) == 0) && (d0 + 31 < D)) {
                const uint4* gp = reinterpret_cast<const uint4*>(static_cast<const __half*>(Q) + off + d0);
                reinterpret_cast<uint4*>(tmp)[0] = gp[0];
                reinterpret_cast<uint4*>(tmp)[1] = gp[1];
                reinterpret_cast<uint4*>(tmp)[2] = gp[2];
                reinterpret_cast<uint4*>(tmp)[3] = gp[3];
            } else {
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    int c0 = d0 + 2 * i, c1 = c0 + 1;
                    tmp[i] = {c0 < D ? load_f16(Q, off + c0, DTYPE) : (_Float16)0.0f,
                              c1 < D ? load_f16(Q, off + c1, DTYPE) : (_Float16)0.0f};
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                int c0 = d0 + 2 * i, c1 = c0 + 1;
                tmp[i] = {c0 < D ? load_f16(Q, off + c0, DTYPE) : (_Float16)0.0f,
                          c1 < D ? load_f16(Q, off + c1, DTYPE) : (_Float16)0.0f};
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) tmp[i] = {(_Float16)0.0f, (_Float16)0.0f};
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) sQ[k0 + i][r] = tmp[i];
}

template <int DTYPE>
__device__ __forceinline__ void load_k_transposed(
    const void* __restrict__ K, int64_t head_off, int kv_start, int L_kv, int D,
    f16x2 sK[64][32], int tid)
{
    const int c = tid >> 3;
    const int k0 = (tid & 7) * 8;
    const int d0 = k0 * 2;
    const int g_row = kv_start + c;
    f16x2 tmp[8];
    if (g_row < L_kv) {
        const int64_t off = head_off + static_cast<int64_t>(g_row) * D;
        if constexpr (DTYPE == kF16) {
            if (((reinterpret_cast<uintptr_t>(K) & 15) == 0) && ((D & 7) == 0) && (d0 + 15 < D)) {
                const uint4* gp = reinterpret_cast<const uint4*>(static_cast<const __half*>(K) + off + d0);
                reinterpret_cast<uint4*>(tmp)[0] = gp[0];
                reinterpret_cast<uint4*>(tmp)[1] = gp[1];
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int c0 = d0 + 2 * i, c1 = c0 + 1;
                    tmp[i] = {c0 < D ? load_f16(K, off + c0, DTYPE) : (_Float16)0.0f,
                              c1 < D ? load_f16(K, off + c1, DTYPE) : (_Float16)0.0f};
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int c0 = d0 + 2 * i, c1 = c0 + 1;
                tmp[i] = {c0 < D ? load_f16(K, off + c0, DTYPE) : (_Float16)0.0f,
                          c1 < D ? load_f16(K, off + c1, DTYPE) : (_Float16)0.0f};
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) tmp[i] = {(_Float16)0.0f, (_Float16)0.0f};
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) sK[k0 + i][c] = tmp[i];
}

template <int DTYPE>
__device__ __forceinline__ void load_v_packed(
    const void* __restrict__ V, int64_t head_off, int kv_start, int L_kv, int D,
    f16x2 sV[16][128], int tid)
{
    const int p = tid >> 4;
    const int d0 = (tid & 15) * 8;
    const int r0 = kv_start + 2 * p;
    const int r1 = r0 + 1;
    _Float16 a0[8], a1[8];
    if (r0 < L_kv) {
        const int64_t off0 = head_off + static_cast<int64_t>(r0) * D;
        if constexpr (DTYPE == kF16) {
            if (((reinterpret_cast<uintptr_t>(V) & 15) == 0) && ((D & 7) == 0) && (d0 + 7 < D)) {
                *reinterpret_cast<uint4*>(a0) = *reinterpret_cast<const uint4*>(static_cast<const __half*>(V) + off0 + d0);
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) a0[i] = (d0 + i < D) ? load_f16(V, off0 + d0 + i, DTYPE) : (_Float16)0.0f;
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) a0[i] = (d0 + i < D) ? load_f16(V, off0 + d0 + i, DTYPE) : (_Float16)0.0f;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) a0[i] = (_Float16)0.0f;
    }
    if (r1 < L_kv) {
        const int64_t off1 = head_off + static_cast<int64_t>(r1) * D;
        if constexpr (DTYPE == kF16) {
            if (((reinterpret_cast<uintptr_t>(V) & 15) == 0) && ((D & 7) == 0) && (d0 + 7 < D)) {
                *reinterpret_cast<uint4*>(a1) = *reinterpret_cast<const uint4*>(static_cast<const __half*>(V) + off1 + d0);
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) a1[i] = (d0 + i < D) ? load_f16(V, off1 + d0 + i, DTYPE) : (_Float16)0.0f;
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) a1[i] = (d0 + i < D) ? load_f16(V, off1 + d0 + i, DTYPE) : (_Float16)0.0f;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) a1[i] = (_Float16)0.0f;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) sV[p][d0 + i] = {a0[i], a1[i]};
}

template <int DTYPE, bool IS_CAUSAL, bool HAS_MASK>
__global__ __launch_bounds__(256, 2)
void gfx906_flash_attn_28kb_d128_kernel(
    const void* __restrict__ Q,
    const void* __restrict__ K,
    const void* __restrict__ V,
    void* __restrict__ O,
    int /*B*/, int H_q, int H_kv,
    int L_q, int L_kv, int D,
    float scale,
    const void* __restrict__ mask,
    int mask_type,
    int64_t m_sb, int64_t m_sh, int64_t m_sq, int64_t m_skv)
{
    constexpr int BR = 64;
    constexpr int BC = 32;

    // 28,672 B total LDS -> 2 workgroups/CU (8 waves/CU = 2 waves/SIMD)!
    __shared__ f16x2 sQ[64][BR];        // 16,384 B
    __shared__ union {
        f16x2 sK[64][BC];               //  8,192 B
        f16x2 sV[BC / 2][128];          //  8,192 B
    } uKV;
    __shared__ f16x2 sP[BC / 2][BR];    //  4,096 B

    const int q_block = blockIdx.x;
    const int bh = blockIdx.y;
    const int b = bh / H_q;
    const int h_q = bh % H_q;
    const int h_kv = h_q / (H_q / H_kv);
    const int q_start = q_block * BR;

    const int tid = threadIdx.x;        // 0..255
    const int ty = tid >> 4;            // 0..15 -> owns Q-rows [ty*4 .. ty*4+3]
    const int tx = tid & 15;            // 0..15
    const int tx_c = tx & 7;            // 0..7 -> owns K-cols [tx_c*4 .. tx_c*4+3]
    const int tx_half = tx >> 3;        // 0 or 1 -> K-half [0..31] or [32..63]
    const int r0 = ty * 4;
    const int c0 = tx_c * 4;
    const int d0 = tx * 8;

    const int64_t q_head_off  = (static_cast<int64_t>(b) * H_q + h_q) * L_q * D;
    const int64_t kv_head_off = (static_cast<int64_t>(b) * H_kv + h_kv) * L_kv * D;

    load_q_transposed<DTYPE>(Q, q_head_off, q_start, L_q, D, sQ, tid);

    float o_acc[4][8];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            o_acc[i][j] = 0.0f;

    float m_i[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float l_i[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    __syncthreads();

    int kv_limit = L_kv;
    if constexpr (IS_CAUSAL) {
        int max_q_in_block = min(q_start + BR - 1, L_q - 1);
        kv_limit = min(L_kv, max_q_in_block + 1);
    }

    constexpr float kLog2E = 1.4426950408889634f;
    const float scale_log2e = scale * kLog2E;
    const int k_begin = tx_half * 32;
    const int k_end = k_begin + 32;

    for (int kv_start = 0; kv_start < kv_limit; kv_start += BC) {
        // --------------------------------------------------------------------
        // Phase 1: Load K[32, 128] into uKV.sK[64][32], compute 4x4 Q@K^T
        // --------------------------------------------------------------------
        load_k_transposed<DTYPE>(K, kv_head_off, kv_start, L_kv, D, uKV.sK, tid);
        __syncthreads();

        float s_acc[4][4];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                s_acc[i][j] = 0.0f;

        #pragma unroll 1
        for (int k = k_begin; k < k_end; ++k) {
            uint4 qv = *reinterpret_cast<const uint4*>(&sQ[k][r0]);
            uint4 kv = *reinterpret_cast<const uint4*>(&uKV.sK[k][c0]);
            f16x2 q0 = *reinterpret_cast<const f16x2*>(&qv.x);
            f16x2 q1 = *reinterpret_cast<const f16x2*>(&qv.y);
            f16x2 q2 = *reinterpret_cast<const f16x2*>(&qv.z);
            f16x2 q3 = *reinterpret_cast<const f16x2*>(&qv.w);
            f16x2 k0 = *reinterpret_cast<const f16x2*>(&kv.x);
            f16x2 k1 = *reinterpret_cast<const f16x2*>(&kv.y);
            f16x2 k2 = *reinterpret_cast<const f16x2*>(&kv.z);
            f16x2 k3 = *reinterpret_cast<const f16x2*>(&kv.w);

            s_acc[0][0] = fdot2(q0, k0, s_acc[0][0]); s_acc[0][1] = fdot2(q0, k1, s_acc[0][1]);
            s_acc[0][2] = fdot2(q0, k2, s_acc[0][2]); s_acc[0][3] = fdot2(q0, k3, s_acc[0][3]);
            s_acc[1][0] = fdot2(q1, k0, s_acc[1][0]); s_acc[1][1] = fdot2(q1, k1, s_acc[1][1]);
            s_acc[1][2] = fdot2(q1, k2, s_acc[1][2]); s_acc[1][3] = fdot2(q1, k3, s_acc[1][3]);
            s_acc[2][0] = fdot2(q2, k0, s_acc[2][0]); s_acc[2][1] = fdot2(q2, k1, s_acc[2][1]);
            s_acc[2][2] = fdot2(q2, k2, s_acc[2][2]); s_acc[2][3] = fdot2(q2, k3, s_acc[2][3]);
            s_acc[3][0] = fdot2(q3, k0, s_acc[3][0]); s_acc[3][1] = fdot2(q3, k1, s_acc[3][1]);
            s_acc[3][2] = fdot2(q3, k2, s_acc[3][2]); s_acc[3][3] = fdot2(q3, k3, s_acc[3][3]);
        }

        // Combine the 2 K-halves (tx_half=0 and tx_half=1 are separated by lane XOR 8!)
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                s_acc[i][j] += __shfl_xor(s_acc[i][j], 8, 64);
            }
        }

        // --------------------------------------------------------------------
        // Phase 2: Register-only Online Softmax + write 4 KB sP[16][64]
        // --------------------------------------------------------------------
        float alpha[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int q_idx = q_start + r0 + i;
            float sc[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int kv_idx = kv_start + c0 + j;
                float v;
                if (kv_idx >= L_kv) {
                    v = -INFINITY;
                } else if constexpr (IS_CAUSAL) {
                    v = (kv_idx > q_idx) ? -INFINITY : (s_acc[i][j] * scale_log2e);
                } else {
                    v = s_acc[i][j] * scale_log2e;
                }
                if constexpr (HAS_MASK) {
                    if (kv_idx < L_kv && q_idx < L_q) {
                        float mb = load_mask_bias(mask, mask_type, b, h_q, q_idx, kv_idx, m_sb, m_sh, m_sq, m_skv);
                        v = (isinf(mb) && mb < 0.0f) ? -INFINITY : (v + mb * kLog2E);
                    }
                }
                sc[j] = v;
            }

            // Reduce max across 8 lanes (tx_c = 0..7 -> 32 cols)
            float m_tile = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
            m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 1, 64));
            m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 2, 64));
            m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 4, 64));

            const float m_new = fmaxf(m_i[i], m_tile);
            const float a = (m_i[i] == -INFINITY) ? 0.0f : exp2f(m_i[i] - m_new);
            alpha[i] = a;

            const float e0 = (sc[0] == -INFINITY) ? 0.0f : exp2f(sc[0] - m_new);
            const float e1 = (sc[1] == -INFINITY) ? 0.0f : exp2f(sc[1] - m_new);
            const float e2 = (sc[2] == -INFINITY) ? 0.0f : exp2f(sc[2] - m_new);
            const float e3 = (sc[3] == -INFINITY) ? 0.0f : exp2f(sc[3] - m_new);

            float l_tile = (e0 + e1) + (e2 + e3);
            l_tile += __shfl_xor(l_tile, 1, 64);
            l_tile += __shfl_xor(l_tile, 2, 64);
            l_tile += __shfl_xor(l_tile, 4, 64);

            l_i[i] = l_i[i] * a + l_tile;
            m_i[i] = m_new;

            if (tx_half == 0) {
                sP[tx_c * 2 + 0][r0 + i] = {static_cast<_Float16>(e0), static_cast<_Float16>(e1)};
                sP[tx_c * 2 + 1][r0 + i] = {static_cast<_Float16>(e2), static_cast<_Float16>(e3)};
            }
        }

        // Wait for Phase 1 reads of uKV.sK before overwriting with uKV.sV!
        __syncthreads();

        // --------------------------------------------------------------------
        // Phase 3: Load V[32, 128] into uKV.sV[16][128], compute O = alpha*O + P@V
        // --------------------------------------------------------------------
        load_v_packed<DTYPE>(V, kv_head_off, kv_start, L_kv, D, uKV.sV, tid);
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float a = alpha[i];
            #pragma unroll
            for (int j = 0; j < 8; ++j) o_acc[i][j] *= a;
        }

        #pragma unroll 1
        for (int p = 0; p < 16; ++p) {
            uint4 pv  = *reinterpret_cast<const uint4*>(&sP[p][r0]);
            uint4 vv0 = *reinterpret_cast<const uint4*>(&uKV.sV[p][d0 + 0]);
            uint4 vv1 = *reinterpret_cast<const uint4*>(&uKV.sV[p][d0 + 4]);

            f16x2 p0 = *reinterpret_cast<const f16x2*>(&pv.x);
            f16x2 p1 = *reinterpret_cast<const f16x2*>(&pv.y);
            f16x2 p2 = *reinterpret_cast<const f16x2*>(&pv.z);
            f16x2 p3 = *reinterpret_cast<const f16x2*>(&pv.w);

            f16x2 v0 = *reinterpret_cast<const f16x2*>(&vv0.x);
            f16x2 v1 = *reinterpret_cast<const f16x2*>(&vv0.y);
            f16x2 v2 = *reinterpret_cast<const f16x2*>(&vv0.z);
            f16x2 v3 = *reinterpret_cast<const f16x2*>(&vv0.w);
            f16x2 v4 = *reinterpret_cast<const f16x2*>(&vv1.x);
            f16x2 v5 = *reinterpret_cast<const f16x2*>(&vv1.y);
            f16x2 v6 = *reinterpret_cast<const f16x2*>(&vv1.z);
            f16x2 v7 = *reinterpret_cast<const f16x2*>(&vv1.w);

            o_acc[0][0] = fdot2(p0, v0, o_acc[0][0]); o_acc[0][1] = fdot2(p0, v1, o_acc[0][1]);
            o_acc[0][2] = fdot2(p0, v2, o_acc[0][2]); o_acc[0][3] = fdot2(p0, v3, o_acc[0][3]);
            o_acc[0][4] = fdot2(p0, v4, o_acc[0][4]); o_acc[0][5] = fdot2(p0, v5, o_acc[0][5]);
            o_acc[0][6] = fdot2(p0, v6, o_acc[0][6]); o_acc[0][7] = fdot2(p0, v7, o_acc[0][7]);

            o_acc[1][0] = fdot2(p1, v0, o_acc[1][0]); o_acc[1][1] = fdot2(p1, v1, o_acc[1][1]);
            o_acc[1][2] = fdot2(p1, v2, o_acc[1][2]); o_acc[1][3] = fdot2(p1, v3, o_acc[1][3]);
            o_acc[1][4] = fdot2(p1, v4, o_acc[1][4]); o_acc[1][5] = fdot2(p1, v5, o_acc[1][5]);
            o_acc[1][6] = fdot2(p1, v6, o_acc[1][6]); o_acc[1][7] = fdot2(p1, v7, o_acc[1][7]);

            o_acc[2][0] = fdot2(p2, v0, o_acc[2][0]); o_acc[2][1] = fdot2(p2, v1, o_acc[2][1]);
            o_acc[2][2] = fdot2(p2, v2, o_acc[2][2]); o_acc[2][3] = fdot2(p2, v3, o_acc[2][3]);
            o_acc[2][4] = fdot2(p2, v4, o_acc[2][4]); o_acc[2][5] = fdot2(p2, v5, o_acc[2][5]);
            o_acc[2][6] = fdot2(p2, v6, o_acc[2][6]); o_acc[2][7] = fdot2(p2, v7, o_acc[2][7]);

            o_acc[3][0] = fdot2(p3, v0, o_acc[3][0]); o_acc[3][1] = fdot2(p3, v1, o_acc[3][1]);
            o_acc[3][2] = fdot2(p3, v2, o_acc[3][2]); o_acc[3][3] = fdot2(p3, v3, o_acc[3][3]);
            o_acc[3][4] = fdot2(p3, v4, o_acc[3][4]); o_acc[3][5] = fdot2(p3, v5, o_acc[3][5]);
            o_acc[3][6] = fdot2(p3, v6, o_acc[3][6]); o_acc[3][7] = fdot2(p3, v7, o_acc[3][7]);
        }

        __syncthreads();
    }

    // Final normalize and write O[q_start + ty*4 + i, tx*8 + j]
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int q_idx = q_start + r0 + i;
        if (q_idx >= L_q) continue;
        const float inv_l = (l_i[i] > 0.0f) ? (1.0f / l_i[i]) : 0.0f;
        const int64_t o_row_off = q_head_off + static_cast<int64_t>(q_idx) * D;
        if constexpr (DTYPE == kF16) {
            if (((reinterpret_cast<uintptr_t>(O) & 15) == 0) && ((D & 7) == 0) && (d0 + 7 < D)) {
                uint4 raw;
                __half* hp = reinterpret_cast<__half*>(&raw);
                #pragma unroll
                for (int j = 0; j < 8; ++j) hp[j] = __float2half(o_acc[i][j] * inv_l);
                *reinterpret_cast<uint4*>(static_cast<__half*>(O) + o_row_off + d0) = raw;
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (d0 + j < D) store_f32(O, o_row_off + d0 + j, o_acc[i][j] * inv_l, DTYPE);
                }
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (d0 + j < D) store_f32(O, o_row_off + d0 + j, o_acc[i][j] * inv_l, DTYPE);
            }
        }
    }
}

// ============================================================================
// Full-Range IEEE FP32 FlashAttention-2 Kernel (for FP32 & BF16 inputs)
// Avoids _Float16 truncation/overflow (>65504 -> Inf/NaN) and subnormal underflow
// while keeping O(1) VRAM and 21.1 KiB LDS (zero bank conflicts, 0 spill).
// Tile: Br = 32 Q-rows, Bc = 32 KV-cols, Block = 256 threads (32 rows x 8 lanes)
// ============================================================================

template <int DTYPE, bool IS_CAUSAL, bool HAS_MASK>
__global__ __launch_bounds__(256, 2)
void gfx906_flash_attn_f32_d128_kernel(
    const void* __restrict__ Q,
    const void* __restrict__ K,
    const void* __restrict__ V,
    void* __restrict__ O,
    int /*B*/, int H_q, int H_kv,
    int L_q, int L_kv, int D,
    float scale,
    const void* __restrict__ mask,
    int mask_type,
    int64_t m_sb, int64_t m_sh, int64_t m_sq, int64_t m_skv)
{
    constexpr int BR = 32;
    constexpr int BC = 32;

    // 21,632 B total LDS (uKV padded to 136 floats -> 0 bank conflicts across rows & lanes)
    __shared__ float uKV[BC][136]; // 17,408 B (reused for K then V)
    __shared__ float sP[BR][33];   //  4,224 B

    const int q_block = blockIdx.x;
    const int bh = blockIdx.y;
    const int b = bh / H_q;
    const int h_q = bh % H_q;
    const int h_kv = h_q / (H_q / H_kv);
    const int q_start = q_block * BR;

    const int tid = threadIdx.x;   // 0..255
    const int r = tid >> 3;        // 0..31 (row inside tile)
    const int lane = tid & 7;      // 0..7  (all 8 lanes share one Wave64!)
    const int q_idx = q_start + r;

    const int64_t q_head_off  = (static_cast<int64_t>(b) * H_q + h_q) * L_q * D;
    const int64_t kv_head_off = (static_cast<int64_t>(b) * H_kv + h_kv) * L_kv * D;

    float q_reg[16];
    if (q_idx < L_q) {
        const int64_t q_off = q_head_off + static_cast<int64_t>(q_idx) * D;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int d = i * 8 + lane;
            q_reg[i] = (d < D) ? load_f32(Q, q_off + d, DTYPE) : 0.0f;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) q_reg[i] = 0.0f;
    }

    float o_acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) o_acc[i] = 0.0f;

    float m_i = -INFINITY;
    float l_i = 0.0f;

    int kv_limit = L_kv;
    if constexpr (IS_CAUSAL) {
        int max_q_in_block = min(q_start + BR - 1, L_q - 1);
        kv_limit = min(L_kv, max_q_in_block + 1);
    }

    constexpr float kLog2E = 1.4426950408889634f;
    const float scale_log2e = scale * kLog2E;

    for (int kv_start = 0; kv_start < kv_limit; kv_start += BC) {
        // Phase 1: Load K[32, D] into uKV[32][136]
        const int kv_row = kv_start + r;
        if (kv_row < L_kv) {
            const int64_t k_off = kv_head_off + static_cast<int64_t>(kv_row) * D;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int d = i * 8 + lane;
                uKV[r][d] = (d < D) ? load_f32(K, k_off + d, DTYPE) : 0.0f;
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) uKV[r][i * 8 + lane] = 0.0f;
        }
        __syncthreads();

        // Compute Q @ K^T in full FP32; each lane retains 4 scores [lane*4 .. lane*4+3]
        float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
        #pragma unroll 1
        for (int g = 0; g < 8; ++g) {
            const int j0 = g * 4;
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int d = i * 8 + lane;
                const float qv = q_reg[i];
                p0 = fmaf(qv, uKV[j0 + 0][d], p0);
                p1 = fmaf(qv, uKV[j0 + 1][d], p1);
                p2 = fmaf(qv, uKV[j0 + 2][d], p2);
                p3 = fmaf(qv, uKV[j0 + 3][d], p3);
            }
            p0 += __shfl_xor(p0, 1, 64); p0 += __shfl_xor(p0, 2, 64); p0 += __shfl_xor(p0, 4, 64);
            p1 += __shfl_xor(p1, 1, 64); p1 += __shfl_xor(p1, 2, 64); p1 += __shfl_xor(p1, 4, 64);
            p2 += __shfl_xor(p2, 1, 64); p2 += __shfl_xor(p2, 2, 64); p2 += __shfl_xor(p2, 4, 64);
            p3 += __shfl_xor(p3, 1, 64); p3 += __shfl_xor(p3, 2, 64); p3 += __shfl_xor(p3, 4, 64);
            if (g == lane) {
                sc0 = p0; sc1 = p1; sc2 = p2; sc3 = p3;
            }
        }

        // Phase 2: Online Softmax in full FP32
        auto apply_score_mods = [&](float dot, int c) -> float {
            const int kv_idx = kv_start + lane * 4 + c;
            float v;
            if (kv_idx >= L_kv) {
                v = -INFINITY;
            } else if constexpr (IS_CAUSAL) {
                v = (kv_idx > q_idx) ? -INFINITY : (dot * scale_log2e);
            } else {
                v = dot * scale_log2e;
            }
            if constexpr (HAS_MASK) {
                if (kv_idx < L_kv && q_idx < L_q) {
                    float mb = load_mask_bias(mask, mask_type, b, h_q, q_idx, kv_idx, m_sb, m_sh, m_sq, m_skv);
                    v = (isinf(mb) && mb < 0.0f) ? -INFINITY : (v + mb * kLog2E);
                }
            }
            return v;
        };

        sc0 = apply_score_mods(sc0, 0);
        sc1 = apply_score_mods(sc1, 1);
        sc2 = apply_score_mods(sc2, 2);
        sc3 = apply_score_mods(sc3, 3);

        float m_tile = fmaxf(fmaxf(sc0, sc1), fmaxf(sc2, sc3));
        m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 1, 64));
        m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 2, 64));
        m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 4, 64));

        const float m_new = fmaxf(m_i, m_tile);
        const float alpha = (m_i == -INFINITY) ? 0.0f : exp2f(m_i - m_new);

        const float e0 = (sc0 == -INFINITY) ? 0.0f : exp2f(sc0 - m_new);
        const float e1 = (sc1 == -INFINITY) ? 0.0f : exp2f(sc1 - m_new);
        const float e2 = (sc2 == -INFINITY) ? 0.0f : exp2f(sc2 - m_new);
        const float e3 = (sc3 == -INFINITY) ? 0.0f : exp2f(sc3 - m_new);

        float l_tile = (e0 + e1) + (e2 + e3);
        l_tile += __shfl_xor(l_tile, 1, 64);
        l_tile += __shfl_xor(l_tile, 2, 64);
        l_tile += __shfl_xor(l_tile, 4, 64);

        l_i = l_i * alpha + l_tile;
        m_i = m_new;

        sP[r][lane * 4 + 0] = e0;
        sP[r][lane * 4 + 1] = e1;
        sP[r][lane * 4 + 2] = e2;
        sP[r][lane * 4 + 3] = e3;

        // Wait for Phase 1 reads of uKV (K) before overwriting with V
        __syncthreads();

        // Phase 3: Load V[32, D] into uKV[32][136], compute O = alpha*O + P@V
        if (kv_row < L_kv) {
            const int64_t v_off = kv_head_off + static_cast<int64_t>(kv_row) * D;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int d = i * 8 + lane;
                uKV[r][d] = (d < D) ? load_f32(V, v_off + d, DTYPE) : 0.0f;
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) uKV[r][i * 8 + lane] = 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < 16; ++i) o_acc[i] *= alpha;

        #pragma unroll 1
        for (int j = 0; j < 32; ++j) {
            const float p = sP[r][j];
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                o_acc[i] = fmaf(p, uKV[j][i * 8 + lane], o_acc[i]);
            }
        }
        __syncthreads();
    }

    if (q_idx < L_q) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        const int64_t o_row_off = q_head_off + static_cast<int64_t>(q_idx) * D;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int d = i * 8 + lane;
            if (d < D) store_f32(O, o_row_off + d, o_acc[i] * inv_l, DTYPE);
        }
    }
}

template <int DTYPE>
static void dispatch_fa_f16(
    const void* Q, const void* K, const void* V, void* O,
    int B, int H_q, int H_kv, int L_q, int L_kv, int D,
    float scale, int is_causal,
    const void* mask, int mask_type,
    int64_t m_sb, int64_t m_sh, int64_t m_sq, int64_t m_skv,
    hipStream_t stream)
{
    dim3 grid((L_q + 63) / 64, B * H_q);
    const bool has_mask = (mask != nullptr && mask_type != kMaskNone);
    if (is_causal) {
        if (has_mask) {
            gfx906_flash_attn_28kb_d128_kernel<DTYPE, true, true><<<grid, 256, 0, stream>>>(
                Q, K, V, O, B, H_q, H_kv, L_q, L_kv, D, scale, mask, mask_type, m_sb, m_sh, m_sq, m_skv);
        } else {
            gfx906_flash_attn_28kb_d128_kernel<DTYPE, true, false><<<grid, 256, 0, stream>>>(
                Q, K, V, O, B, H_q, H_kv, L_q, L_kv, D, scale, nullptr, 0, 0, 0, 0, 0);
        }
    } else {
        if (has_mask) {
            gfx906_flash_attn_28kb_d128_kernel<DTYPE, false, true><<<grid, 256, 0, stream>>>(
                Q, K, V, O, B, H_q, H_kv, L_q, L_kv, D, scale, mask, mask_type, m_sb, m_sh, m_sq, m_skv);
        } else {
            gfx906_flash_attn_28kb_d128_kernel<DTYPE, false, false><<<grid, 256, 0, stream>>>(
                Q, K, V, O, B, H_q, H_kv, L_q, L_kv, D, scale, nullptr, 0, 0, 0, 0, 0);
        }
    }
}

template <int DTYPE>
static void dispatch_fa_f32(
    const void* Q, const void* K, const void* V, void* O,
    int B, int H_q, int H_kv, int L_q, int L_kv, int D,
    float scale, int is_causal,
    const void* mask, int mask_type,
    int64_t m_sb, int64_t m_sh, int64_t m_sq, int64_t m_skv,
    hipStream_t stream)
{
    dim3 grid((L_q + 31) / 32, B * H_q);
    const bool has_mask = (mask != nullptr && mask_type != kMaskNone);
    if (is_causal) {
        if (has_mask) {
            gfx906_flash_attn_f32_d128_kernel<DTYPE, true, true><<<grid, 256, 0, stream>>>(
                Q, K, V, O, B, H_q, H_kv, L_q, L_kv, D, scale, mask, mask_type, m_sb, m_sh, m_sq, m_skv);
        } else {
            gfx906_flash_attn_f32_d128_kernel<DTYPE, true, false><<<grid, 256, 0, stream>>>(
                Q, K, V, O, B, H_q, H_kv, L_q, L_kv, D, scale, nullptr, 0, 0, 0, 0, 0);
        }
    } else {
        if (has_mask) {
            gfx906_flash_attn_f32_d128_kernel<DTYPE, false, true><<<grid, 256, 0, stream>>>(
                Q, K, V, O, B, H_q, H_kv, L_q, L_kv, D, scale, mask, mask_type, m_sb, m_sh, m_sq, m_skv);
        } else {
            gfx906_flash_attn_f32_d128_kernel<DTYPE, false, false><<<grid, 256, 0, stream>>>(
                Q, K, V, O, B, H_q, H_kv, L_q, L_kv, D, scale, nullptr, 0, 0, 0, 0, 0);
        }
    }
}

}  // namespace krea2_gfx906_fa

extern "C" int krea2_gfx906_flash_attn_fwd(
    const void* Q, const void* K, const void* V, void* O,
    int B, int H_q, int H_kv, int L_q, int L_kv, int D,
    float scale, int dtype_code, int is_causal,
    const void* mask, int mask_type,
    int64_t m_sb, int64_t m_sh, int64_t m_sq, int64_t m_skv,
    void* stream_ptr)
{
    using namespace krea2_gfx906_fa;
    if (B <= 0 || H_q <= 0 || H_kv <= 0 || L_q <= 0 || L_kv <= 0 || D <= 0 || D > 128) {
        return -1;
    }
    if (H_q % H_kv != 0) return -2;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    if (dtype_code == kF16) {
        dispatch_fa_f16<kF16>(Q, K, V, O, B, H_q, H_kv, L_q, L_kv, D, scale, is_causal,
                              mask, mask_type, m_sb, m_sh, m_sq, m_skv, stream);
    } else if (dtype_code == kBF16) {
        dispatch_fa_f32<kBF16>(Q, K, V, O, B, H_q, H_kv, L_q, L_kv, D, scale, is_causal,
                               mask, mask_type, m_sb, m_sh, m_sq, m_skv, stream);
    } else {
        dispatch_fa_f32<kF32>(Q, K, V, O, B, H_q, H_kv, L_q, L_kv, D, scale, is_causal,
                              mask, mask_type, m_sb, m_sh, m_sq, m_skv, stream);
    }
    return static_cast<int>(hipGetLastError());
}
