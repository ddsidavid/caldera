// src/kernels/cuda/window_gemm_f8.cu - the decode window products against FP8 E4M3 (window_gemm_sliced.cuh), BF16 and Q8
// matrices (window_gemm.cuh).
// Adapted from Infernix (Ian Ranson and contributors), Apache-2.0: see THIRD_PARTY_LICENSES.
#include "window_gemm_kernels.hpp"
#include "window_gemm_sliced.cuh"

#include <cuda_fp8.h>

namespace basalt::kernels::wgemm::detail {
namespace {
constexpr int RS = 64, CH = 128, ST = 4, MW = 1;

struct QuantFp8Batch {
    const uint16_t* src[kMaxMatrices];
    uint8_t* dst[kMaxMatrices];
    float* sc[kMaxMatrices];
};

// C-10 P2: 1-CTA-per-row BF16 -> per-row E4M3 quantizer (up to 3 unique inputs in 1 PDL launch).
__global__ void __launch_bounds__(256) wgemm_quant_bf16_to_fp8_kernel(const QuantFp8Batch q, int64_t K) {
    __shared__ float sm_max[8];
    pdl_wait();
    const int u = (int) blockIdx.y;
    const int row = (int) blockIdx.x;
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint16_t* xr = q.src[u] + (int64_t) row * K;
    uint8_t* dr = q.dst[u] + (int64_t) row * K;

    float am = 0.0f;
    for (int64_t c = (int64_t) tid * 8; c < K; c += 256 * 8) {
        const uint4 v = *reinterpret_cast<const uint4*>(xr + c);
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[i]));
            am = fmaxf(am, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    if (lane == 0) sm_max[warp] = am;
    __syncthreads();
    if (warp == 0) {
        am = lane < 8 ? sm_max[lane] : 0.0f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        if (lane == 0) sm_max[0] = am;
    }
    __syncthreads();
    const float sc = fmaxf(sm_max[0], 0.0f) * (1.0f / 448.0f);
    const float raw_inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
    const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;
    if (tid == 0) q.sc[u][row] = sc;
    pdl_launch_dependents();

    for (int64_t c = (int64_t) tid * 16; c < K; c += 256 * 16) {
        const uint4 v0 = *reinterpret_cast<const uint4*>(xr + c);
        const uint4 v1 = *reinterpret_cast<const uint4*>(xr + c + 8);
        const uint32_t w[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        uint32_t out4[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[2 * i]));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[2 * i + 1]));
            const uint8_t b0 = (uint8_t) __nv_cvt_float_to_fp8(f0.x * inv, __NV_SATFINITE, __NV_E4M3);
            const uint8_t b1 = (uint8_t) __nv_cvt_float_to_fp8(f0.y * inv, __NV_SATFINITE, __NV_E4M3);
            const uint8_t b2 = (uint8_t) __nv_cvt_float_to_fp8(f1.x * inv, __NV_SATFINITE, __NV_E4M3);
            const uint8_t b3 = (uint8_t) __nv_cvt_float_to_fp8(f1.y * inv, __NV_SATFINITE, __NV_E4M3);
            out4[i] = (uint32_t) b0 | ((uint32_t) b1 << 8) | ((uint32_t) b2 << 16) | ((uint32_t) b3 << 24);
        }
        *reinterpret_cast<uint4*>(dr + c) = make_uint4(out4[0], out4[1], out4[2], out4[3]);
    }
}

// Wave 3B (C-10 P2 v2): 1-pass register-cached 1-CTA-per-row BF16 -> 2-term residual E4M3 quantizer (0.07% RMS < BF16).
// Writes dst0 at dst[u] + row*K, dst1 at dst[u] + (T + row)*K, sc0 at sc[u][row], sc1 at sc[u][T + row].
__global__ void __launch_bounds__(256) wgemm_quant_bf16_to_fp8_two_kernel(const QuantFp8Batch q, int T, int64_t K) {
    __shared__ float sm_max[8];
    pdl_wait();
    const int u = (int) blockIdx.y;
    const int row = (int) blockIdx.x;
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint16_t* xr = q.src[u] + (int64_t) row * K;
    uint8_t* dr0 = q.dst[u] + (int64_t) row * K;
    uint8_t* dr1 = q.dst[u] + (int64_t) (T + row) * K;
    const int64_t nb = K >> 4;   // 16-value chunks

    auto block_amax = [&](float am) -> float {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        if (lane == 0) sm_max[warp] = am;
        __syncthreads();
        if (warp == 0) {
            am = lane < 8 ? sm_max[lane] : 0.0f;
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            if (lane == 0) sm_max[0] = am;
        }
        __syncthreads();
        return sm_max[0];
    };

    if (nb <= 256) {
        // Fast 1-pass path: each thread holds its 16 values in registers across both residual terms (zero 2nd GMEM read!).
        float v[16];
        float am0 = 0.0f;
        if (tid < nb) {
            const uint4 u0 = *reinterpret_cast<const uint4*>(xr + (int64_t) tid * 16);
            const uint4 u1 = *reinterpret_cast<const uint4*>(xr + (int64_t) tid * 16 + 8);
            const uint32_t hw[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hw[i]));
                v[2 * i] = f.x;
                v[2 * i + 1] = f.y;
                am0 = fmaxf(am0, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
        pdl_launch_dependents();
        const float sc0 = fmaxf(block_amax(am0), 0.0f) * (1.0f / 448.0f);
        const float raw_inv0 = sc0 > 0.0f ? (1.0f / sc0) : 0.0f;
        const float inv0 = isfinite(raw_inv0) ? raw_inv0 : 0.0f;
        if (tid == 0) q.sc[u][row] = sc0;

        float am1 = 0.0f;
        if (tid < nb) {
            uint32_t out0[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t p = 0u;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int idx = 4 * i + j;
                    const __nv_fp8_storage_t b = __nv_cvt_float_to_fp8(v[idx] * inv0, __NV_SATFINITE, __NV_E4M3);
                    p |= (uint32_t) (uint8_t) b << (8 * j);
                    const float d = __half2float(__half(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3)));
                    v[idx] -= d * sc0;
                    am1 = fmaxf(am1, fabsf(v[idx]));
                }
                out0[i] = p;
            }
            *reinterpret_cast<uint4*>(dr0 + (int64_t) tid * 16) = make_uint4(out0[0], out0[1], out0[2], out0[3]);
        }
        const float sc1 = fmaxf(block_amax(am1), 0.0f) * (1.0f / 448.0f);
        const float raw_inv1 = sc1 > 0.0f ? (1.0f / sc1) : 0.0f;
        const float inv1 = isfinite(raw_inv1) ? raw_inv1 : 0.0f;
        if (tid == 0) q.sc[u][T + row] = sc1;

        if (tid < nb) {
            uint32_t out1[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t p = 0u;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint8_t b = (uint8_t) __nv_cvt_float_to_fp8(v[4 * i + j] * inv1, __NV_SATFINITE, __NV_E4M3);
                    p |= (uint32_t) b << (8 * j);
                }
                out1[i] = p;
            }
            *reinterpret_cast<uint4*>(dr1 + (int64_t) tid * 16) = make_uint4(out1[0], out1[1], out1[2], out1[3]);
        }
        return;
    }

    // Fallback for K > 4096
    float am0 = 0.0f;
    for (int64_t c = (int64_t) tid * 8; c < K; c += 256 * 8) {
        const uint4 v = *reinterpret_cast<const uint4*>(xr + c);
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[i]));
            am0 = fmaxf(am0, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    const float sc0 = fmaxf(block_amax(am0), 0.0f) * (1.0f / 448.0f);
    const float raw_inv0 = sc0 > 0.0f ? (1.0f / sc0) : 0.0f;
    const float inv0 = isfinite(raw_inv0) ? raw_inv0 : 0.0f;
    if (tid == 0) q.sc[u][row] = sc0;

    float am1 = 0.0f;
    for (int64_t c = (int64_t) tid * 16; c < K; c += 256 * 16) {
        const uint4 u0 = *reinterpret_cast<const uint4*>(xr + c);
        const uint4 u1 = *reinterpret_cast<const uint4*>(xr + c + 8);
        const uint32_t hw[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
        uint32_t out0[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hw[2 * i]));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hw[2 * i + 1]));
            const float vals[4] = {f0.x, f0.y, f1.x, f1.y};
            uint32_t p = 0u;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const __nv_fp8_storage_t b = __nv_cvt_float_to_fp8(vals[j] * inv0, __NV_SATFINITE, __NV_E4M3);
                p |= (uint32_t) (uint8_t) b << (8 * j);
                const float d = __half2float(__half(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3)));
                am1 = fmaxf(am1, fabsf(vals[j] - d * sc0));
            }
            out0[i] = p;
        }
        *reinterpret_cast<uint4*>(dr0 + c) = make_uint4(out0[0], out0[1], out0[2], out0[3]);
    }
    const float sc1 = fmaxf(block_amax(am1), 0.0f) * (1.0f / 448.0f);
    const float raw_inv1 = sc1 > 0.0f ? (1.0f / sc1) : 0.0f;
    const float inv1 = isfinite(raw_inv1) ? raw_inv1 : 0.0f;
    if (tid == 0) q.sc[u][T + row] = sc1;
    pdl_launch_dependents();

    for (int64_t c = (int64_t) tid * 16; c < K; c += 256 * 16) {
        const uint4 u0 = *reinterpret_cast<const uint4*>(xr + c);
        const uint4 u1 = *reinterpret_cast<const uint4*>(xr + c + 8);
        const uint4 q0v = *reinterpret_cast<const uint4*>(dr0 + c);
        const uint32_t hw[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
        const uint32_t q0w[4] = {q0v.x, q0v.y, q0v.z, q0v.w};
        uint32_t out1[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hw[2 * i]));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hw[2 * i + 1]));
            const float vals[4] = {f0.x, f0.y, f1.x, f1.y};
            uint32_t p = 0u;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const __nv_fp8_storage_t b0 = (__nv_fp8_storage_t) ((q0w[i] >> (8 * j)) & 0xffu);
                const float d0 = __half2float(__half(__nv_cvt_fp8_to_halfraw(b0, __NV_E4M3)));
                const uint8_t b1 = (uint8_t) __nv_cvt_float_to_fp8((vals[j] - d0 * sc0) * inv1, __NV_SATFINITE, __NV_E4M3);
                p |= (uint32_t) b1 << (8 * j);
            }
            out1[i] = p;
        }
        *reinterpret_cast<uint4*>(dr1 + c) = make_uint4(out1[0], out1[1], out1[2], out1[3]);
    }
}

// Non-sliced wide 2D-tiled SM120 FP8-2 (2-term residual E4M3, 0.07% RMS < BF16, 252 eff TFLOPS):
//   - kFp8WideBR = 64 weight rows (4 row-warps x 16 rows), BT in {32, 64, 128} tokens, BK = 64 (2 x m16n8k32).
//   - Zero cross-warp K-slice SMEM reduction, 2-3 CTAs/SM (24-40 KiB SMEM vs 72 KiB 1-CTA/SM sliced),
//     and adjacent tok_tiles share each 64-row weight slice once in SM120's 96 MiB L2 instead of reloading 5x across r_groups.
constexpr int kFp8WideBR = 64;
constexpr int kFp8WideBK = 64;

template <int BT, int NST>
struct alignas(128) Fp8TwoWideSmemT {
    alignas(128) uint8_t w_codes[NST][kFp8WideBR][kFp8WideBK];
    alignas(128) uint8_t a_codes[NST][2][BT][kFp8WideBK];
};

template <int BT>
struct alignas(16) Fp8TwoWideEpiSmem {
    alignas(16) float sc0[BT];
    alignas(16) float sc1[BT];
    alignas(16) float rsc[kFp8WideBR];
    alignas(16) float am_v[4][BT];
    alignas(16) int32_t am_i[4][BT];
};

__device__ __forceinline__ int fp8_wide_swz(int r, int q) {
    return (q ^ ((r >> 1) & 3)) << 4;
}

template <int BT, int NST, int TW, int MIN_CTA>
__global__ void __launch_bounds__(128 * TW, MIN_CTA) wgemm_fp8_two_tc_kernel(const Args a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    static_assert(TW == 1 || TW == 2, "TW must be 1 or 2");
    static_assert((BT / TW) % 8 == 0, "tokens per warp must be multiple of 8");
    static_assert(sizeof(Fp8TwoWideSmemT<BT, NST>) >= sizeof(Fp8TwoWideEpiSmem<BT>),
                  "Fp8TwoWideSmemT must cover Fp8TwoWideEpiSmem");
    constexpr int kThreads = 128 * TW;
    constexpr int kVecs = kFp8WideBK / 16;   // 4 x 16B vectors per row per stage
    constexpr int kTokPerWarp = BT / TW;
    constexpr int kNTW = kTokPerWarp / 8;

    extern __shared__ __align__(128) uint8_t smem_raw[];
    auto& sh = *reinterpret_cast<Fp8TwoWideSmemT<BT, NST>*>(smem_raw);

    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
    const int rw = warp & 3;
    const int tw = warp >> 2;
    const int tok_tiles = (a.T + BT - 1) / BT;
    const int tok_tile = (int) blockIdx.x % tok_tiles;
    const int row_tile = (int) blockIdx.x / tok_tiles;
    if (row_tile >= a.tiles) return;

    int mi = 0;
    while (mi + 1 < a.n && row_tile >= a.tile0[mi + 1]) ++mi;
    const int64_t row0 = (int64_t) (row_tile - a.tile0[mi]) * kFp8WideBR;
    const int64_t rows = a.rows[mi];
    const int64_t vrows = a.valid_rows[mi];
    const int64_t K = a.K;
    const int ktiles = (int) (K / kFp8WideBK);
    const int tok0 = tok_tile * BT;
    const int live_t = min(BT, a.T - tok0);

    const uint8_t* W = a.w[mi];
    const uint8_t* act_q0 = a.act_q[mi];
    const uint8_t* act_q1 = act_q0 + (int64_t) a.T * K;
    const float* act_sc0 = a.act_sc[mi];
    const float* act_sc1 = act_sc0 + a.T;

    auto issue_w = [&](int stage, int kt) {
        constexpr int kWVecs = kFp8WideBR * kVecs;
#pragma unroll
        for (int p = tid; p < kWVecs; p += kThreads) {
            const int r = p / kVecs, q = p - r * kVecs;
            const int64_t row = min(row0 + r, rows - 1);
            cp_async<16>(&sh.w_codes[stage][r][fp8_wide_swz(r, q)],
                         W + row * K + (int64_t) kt * kFp8WideBK + q * 16, a.evict_w != 0);
        }
    };

    auto issue_a = [&](int stage, int kt) {
        constexpr int kPerTerm = BT * kVecs;
        constexpr int kAVecs = 2 * kPerTerm;
#pragma unroll
        for (int p = tid; p < kAVecs; p += kThreads) {
            const int tm = p / kPerTerm;
            const int rem = p - tm * kPerTerm;
            const int t = rem / kVecs, q = rem - t * kVecs;
            const int64_t col = min((int64_t) (tok0 + t), (int64_t) (a.T - 1));
            const uint8_t* src = tm ? act_q1 : act_q0;
            cp_async_ca<16>(&sh.a_codes[stage][tm][t][fp8_wide_swz(t, q)],
                            src + col * K + (int64_t) kt * kFp8WideBK + q * 16);
        }
    };

#pragma unroll
    for (int s = 0; s < NST - 1; ++s) {
        if (s < ktiles) issue_w(s, s);
    }
    cp_commit();
    pdl_wait();
    pdl_launch_dependents();

#pragma unroll
    for (int s = 0; s < NST - 1; ++s) {
        if (s < ktiles) issue_a(s, s);
        cp_commit();
    }

    const int am = lane >> 3;
    const int a_row_off = (lane & 7) + ((am & 1) << 3);
    const int a_col_q = (am >> 1) & 1;
    const int b_row_off = lane & 7;
    const int b_col_q = (lane >> 3) & 1;
    const int tw_tok0 = tw * kTokPerWarp;

    float acc0[kNTW][4], acc1[kNTW][4];
#pragma unroll
    for (int t = 0; t < kNTW; ++t) {
        acc0[t][0] = acc0[t][1] = acc0[t][2] = acc0[t][3] = 0.0f;
        acc1[t][0] = acc1[t][1] = acc1[t][2] = acc1[t][3] = 0.0f;
    }

    for (int kt = 0; kt < ktiles; ++kt) {
        const int stage = kt % NST;
        if (kt + NST - 1 < ktiles) {
            const int nst = (kt + NST - 1) % NST;
            issue_w(nst, kt + NST - 1);
            issue_a(nst, kt + NST - 1);
        }
        cp_commit();
        cp_wait<NST - 1>();
        __syncthreads();

        const int w_r = rw * 16 + a_row_off;
#pragma unroll
        for (int k32 = 0; k32 < 2; ++k32) {
            const int w_q = k32 * 2 + a_col_q;
            unsigned wf[4];
            wg_ldsm_x4(wf[0], wf[1], wf[2], wf[3], &sh.w_codes[stage][w_r][fp8_wide_swz(w_r, w_q)]);
            const int a_q = k32 * 2 + b_col_q;
#pragma unroll
            for (int t = 0; t < kNTW; ++t) {
                const int ar = tw_tok0 + t * 8 + b_row_off;
                unsigned b0, b1, b2, b3;
                wg_ldsm_x2(b0, b1, &sh.a_codes[stage][0][ar][fp8_wide_swz(ar, a_q)]);
                wg_ldsm_x2(b2, b3, &sh.a_codes[stage][1][ar][fp8_wide_swz(ar, a_q)]);
                wg_mma_e4m3_16832(acc0[t], wf[0], wf[1], wf[2], wf[3], b0, b1);
                wg_mma_e4m3_16832(acc1[t], wf[0], wf[1], wf[2], wf[3], b2, b3);
            }
        }
        __syncthreads();
    }
    cp_wait<0>();
    __syncthreads();

    auto& epi = *reinterpret_cast<Fp8TwoWideEpiSmem<BT>*>(smem_raw);
    const float w_sc = a.scale[mi] ? *a.scale[mi] : 1.0f;
    const float* rsc_ptr = a.row_scales[mi];
    for (int i = tid; i < BT; i += kThreads) {
        epi.sc0[i] = (i < live_t) ? act_sc0[tok0 + i] : 0.0f;
        epi.sc1[i] = (i < live_t) ? act_sc1[tok0 + i] : 0.0f;
    }
    if (tid < kFp8WideBR) {
        const int64_t r = row0 + tid;
        epi.rsc[tid] = (r < vrows) ? (rsc_ptr ? rsc_ptr[r] : w_sc) : 0.0f;
    }
    __syncthreads();

    const int64_t ld = a.ld_y[mi];
    if (a.epi == (int) Epilogue::Argmax) {
        const float ninf = __int_as_float(0xff800000);
#pragma unroll
        for (int t = 0; t < kNTW; ++t) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int col_l = tw_tok0 + t * 8 + 2 * c + e;
                const float s0 = epi.sc0[col_l];
                const float s1 = epi.sc1[col_l];
                float bv = ninf;
                int32_t bi = 0x7fffffff;
                if (col_l < live_t) {
                    const int rl0 = rw * 16 + g;
                    const int rl1 = rl0 + 8;
                    const int64_t r0 = row0 + rl0;
                    const int64_t r1 = row0 + rl1;
                    if (r0 < vrows) {
                        float v0 = __fmul_rn(fmaf(acc0[t][e], s0, acc1[t][e] * s1), epi.rsc[rl0]);
                        if (a.softcap > 0.0f) v0 = a.softcap * tanhf(v0 * a.inv_softcap);
                        bv = v0;
                        bi = (int32_t) r0;
                    }
                    if (r1 < vrows) {
                        float v1 = __fmul_rn(fmaf(acc0[t][2 + e], s0, acc1[t][2 + e] * s1), epi.rsc[rl1]);
                        if (a.softcap > 0.0f) v1 = a.softcap * tanhf(v1 * a.inv_softcap);
                        if (v1 > bv || (v1 == bv && (int32_t) r1 < bi)) { bv = v1; bi = (int32_t) r1; }
                    }
                }
#pragma unroll
                for (int off = 16; off >= 4; off >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                    const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (g == 0) {
                    epi.am_v[rw][col_l] = bv;
                    epi.am_i[rw][col_l] = bi;
                }
            }
        }
        __syncthreads();
        for (int col_l = tid; col_l < live_t; col_l += kThreads) {
            float bv = epi.am_v[0][col_l];
            int32_t bi = epi.am_i[0][col_l];
#pragma unroll
            for (int w = 1; w < 4; ++w) {
                const float ov = epi.am_v[w][col_l];
                const int32_t oi = epi.am_i[w][col_l];
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            a.argmax_part[(int64_t) (tok0 + col_l) * a.tiles + row_tile] = ArgmaxPair{bv, bi};
        }
        return;
    }

#pragma unroll
    for (int t = 0; t < kNTW; ++t) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col_l = tw_tok0 + t * 8 + 2 * c + (j & 1);
            const int rl = rw * 16 + g + 8 * (j >> 1);
            const int64_t r = row0 + rl;
            if (col_l >= live_t || r >= vrows) continue;
            const int64_t cg = tok0 + col_l;
            const float sum = fmaf(acc0[t][j], epi.sc0[col_l], acc1[t][j] * epi.sc1[col_l]);
            const float v_raw = __fmul_rn(sum, epi.rsc[rl]);
            if (a.epi == (int) Epilogue::AddBf16) {
                uint16_t* d16 = a.y16[mi] + cg * ld + r;
                *d16 = __bfloat16_as_ushort(
                    __float2bfloat16_rn(__fadd_rn(__bfloat162float(__ushort_as_bfloat16(*d16)), v_raw)));
                continue;
            }
            float* dst = a.y[mi] + cg * ld + r;
            float v = v_raw;
            if (a.softcap > 0.0f) v = a.softcap * tanhf(v * a.inv_softcap);
            if (a.epi == (int) Epilogue::Add) *dst += v;
            else *dst = v;
        }
    }
#endif
}

template <int BT, int NST, int TW, int MIN_CTA>
Kernel make_fp8_two_wide_tc() {
    Kernel k;
    k.fn = wgemm_fp8_two_tc_kernel<BT, NST, TW, MIN_CTA>;
    k.threads = 128 * TW;
    k.smem = (int) sizeof(Fp8TwoWideSmemT<BT, NST>);
    k.rs = kFp8WideBR;
    k.ch = kFp8WideBK;
    k.nm = 1;
    return k;
}

}

void quantize_bf16_to_fp8(int n_unique, const uint16_t* const* src, uint8_t* const* dst, float* const* sc,
                          int T, int64_t K, cudaStream_t stream) {
    if (n_unique <= 0 || T <= 0) return;
    QuantFp8Batch qb{};
    for (int i = 0; i < n_unique; ++i) {
        qb.src[i] = src[i];
        qb.dst[i] = dst[i];
        qb.sc[i] = sc[i];
    }
    launch_pdl(wgemm_quant_bf16_to_fp8_kernel, dim3((unsigned) T, (unsigned) n_unique), dim3(256), 0, stream, qb, K);
}

void quantize_bf16_to_fp8_two(int n_unique, const uint16_t* const* src, uint8_t* const* dst, float* const* sc,
                              int T, int64_t K, cudaStream_t stream) {
    if (n_unique <= 0 || T <= 0) return;
    QuantFp8Batch qb{};
    for (int i = 0; i < n_unique; ++i) {
        qb.src[i] = src[i];
        qb.dst[i] = dst[i];
        qb.sc[i] = sc[i];
    }
    launch_pdl(wgemm_quant_bf16_to_fp8_two_kernel, dim3((unsigned) T, (unsigned) n_unique), dim3(256), 0, stream, qb, T, K);
}

template <int KW, int NT> Kernel make_sliced_fp8_tc() {
    constexpr int SST = (KW == 8 && NT == 8) ? 1 : 2;
    using SC = SlicedFp8Cfg<KW, NT, SST>;
    Kernel k;
    k.fn = wgemm_sliced_fp8_tc_kernel<KW, NT, SST>;
    k.threads = SC::kThreads;
    k.smem = SC::kSmem;
    k.rs = 16;
    k.ch = SC::kGroupK;
    return k;
}

const Kernel& f8_tc(int kw, int nt) {
    static const Kernel k[3][2] = {{make_sliced_fp8_tc<2, 4>(), make_sliced_fp8_tc<2, 8>()},
                                   {make_sliced_fp8_tc<4, 4>(), make_sliced_fp8_tc<4, 8>()},
                                   {make_sliced_fp8_tc<8, 4>(), make_sliced_fp8_tc<8, 8>()}};
    return k[kw > 4 ? 2 : kw > 2 ? 1 : 0][nt > 4 ? 1 : 0];
}

template <int KW, int NT> Kernel make_sliced_fp8_two_tc() {
    constexpr int SST = 2;
    using SC = SlicedFp8TwoCfg<KW, NT, SST>;
    Kernel k;
    k.fn = wgemm_sliced_fp8_two_tc_kernel<KW, NT, SST>;
    k.threads = SC::kThreads;
    k.smem = SC::kSmem;
    k.rs = 16;
    k.ch = SC::kGroupK;
    return k;
}

const Kernel& f8_two_tc(int kw, int nt) {
    static const Kernel k[2][2] = {{make_sliced_fp8_two_tc<4, 4>(), make_sliced_fp8_two_tc<4, 8>()},
                                   {make_sliced_fp8_two_tc<8, 4>(), make_sliced_fp8_two_tc<8, 8>()}};
    return k[kw >= 8 ? 1 : 0][nt > 4 ? 1 : 0];
}

const Kernel& f8_two_wide_tc(int bt) {
    static const Kernel k_16  = make_fp8_two_wide_tc<16,  3, 1, 4>();
    static const Kernel k_32  = make_fp8_two_wide_tc<32,  3, 1, 3>();
    static const Kernel k_64  = make_fp8_two_wide_tc<64,  3, 2, 2>();
    static const Kernel k_128 = make_fp8_two_wide_tc<128, 2, 2, 2>();
    return bt >= 128 ? k_128 : bt >= 64 ? k_64 : bt >= 32 ? k_32 : k_16;
}

template <int KW, int NT> Kernel make_sliced() {
    // the stages change only the overlap, never the sums: enable SST=2 wherever 2*kStage <= 48 KiB preserves >=2 CTAs/SM
    constexpr int KB = 1, SST = (KW <= 2 || (KW == 4 && NT <= 4) || (KW == 8 && NT <= 2)) ? 2 : 1;
    using SC = SlicedCfg<KW, KB, NT, SST>;
    Kernel k;
    k.fn = wgemm_sliced_kernel<KW, KB, NT, SST>;
    k.threads = SC::kThreads;
    k.smem = SC::kSmem;
    k.rs = 16;
    k.ch = SC::kGroupK;
    return k;
}

const Kernel& f8(int kw, int nt) {
    static const Kernel k[3][4] = {{make_sliced<2, 1>(), make_sliced<2, 2>(), make_sliced<2, 4>(), make_sliced<2, 8>()},
                                   {make_sliced<4, 1>(), make_sliced<4, 2>(), make_sliced<4, 4>(), make_sliced<4, 8>()},
                                   {make_sliced<8, 1>(), make_sliced<8, 2>(), make_sliced<8, 4>(), make_sliced<8, 8>()}};
    return k[kw > 4 ? 2 : kw > 2 ? 1 : 0][nt > 4 ? 3 : nt > 2 ? 2 : nt > 1 ? 1 : 0];
}

const Kernel& bf16(int nt) {
    constexpr int B = (int) Format::Bf16;
    static const Kernel k1 = make_kernel<B, RS, 1, CH, ST, 1, MW>(), k2 = make_kernel<B, RS, 1, CH, ST, 2, MW>(),
                        k4 = make_kernel<B, RS, 1, CH, ST, 4, MW>(), k8 = make_kernel<B, RS, 1, CH, ST, 8, MW>();
    return nt > 4 ? k8 : nt > 2 ? k4 : nt > 1 ? k2 : k1;
}

const Kernel& q8(int nt) {
    constexpr int Q = (int) Format::Q8;
    static const Kernel k1 = make_kernel<Q, RS, 1, CH, ST, 1, MW>(), k2 = make_kernel<Q, RS, 1, CH, ST, 2, MW>(),
                        k4 = make_kernel<Q, RS, 1, CH, ST, 4, MW>(), k8 = make_kernel<Q, RS, 1, CH, ST, 8, MW>();
    return nt > 4 ? k8 : nt > 2 ? k4 : nt > 1 ? k2 : k1;
}

}  // namespace basalt::kernels::wgemm::detail
