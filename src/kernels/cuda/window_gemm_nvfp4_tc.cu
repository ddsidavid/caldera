// src/kernels/cuda/window_gemm_nvfp4_tc.cu - C-10 P2 & Wave 3B v2: Native SM120 NVFP4 Tensor Core (m16n8k64.e2m1.ue4m3,
// 2,016 TFLOPS) dense GEMM for window_gemm (Format::Nvfp4) with Precision-Ladder multi-term residual activations:
//   - NVFP4-2 (TERMS=2, ~0.7% relL2, 1,008 eff TFLOPS) on SWA visits
//   - NVFP4-3 (TERMS=3, ~0.08% relL2 < BF16, 672 eff TFLOPS) on high_precision Coda (l>=18) & LM Head
//   - Fast 1-pass register-cached 1-CTA/row quantizer (256 th/CTA, zero 2nd GMEM read for K <= 4096)
//   - Wide token tiling BT in {32, 64, 128} (4x fewer LM Head & SWA weight reloads at N=64 verify T=256..436!)
//   - Fixed K-order across all K chunks (zero split-K atomics, 100% bitwise deterministic).
#include "window_gemm_kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace basalt::kernels::wgemm::detail {
namespace {

constexpr int kBR = 64;     // weight rows per CTA (4 row-warps x 16 rows)

template <int TERMS, int BT, int BK, int ST>
struct alignas(128) Nvfp4TcSmemT {
    static constexpr int kK64 = BK / 64;
    alignas(128) uint8_t w_codes[ST][kBR][BK / 2];
    alignas(128) uint8_t a_codes[ST][TERMS][BT][BK / 2];
    alignas(16) uint8_t w_scales[ST][kK64][kBR * 4];
    alignas(16) uint8_t a_scales[ST][TERMS][BT][kK64 * 4];
    alignas(8) uint64_t mbar[ST];
};

// Epilogue scratch aliased onto Nvfp4TcSmemT after the final __syncthreads() + cp_wait<0>()
// (frees up to 4.5 KiB during MMA stages -> unlocks ST=3 at 2 CTAs/SM on BT=128 NVFP4-3 LM Head!).
template <int BT>
struct alignas(16) Nvfp4TcEpiSmem {
    alignas(16) float gs[BT];
    alignas(16) float am_v[4][BT];
    alignas(16) int32_t am_i[4][BT];
};

struct QuantNvfp4Batch {
    const uint16_t* src[kMaxMatrices];
    uint8_t* codes[kMaxMatrices];    // [TERMS][T][K/2]
    uint8_t* scales[kMaxMatrices];   // [TERMS][T][K/16]
    float* gs[kMaxMatrices];         // [T]
};

__device__ __forceinline__ unsigned tc_smem_u32(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }

template <int N>
__device__ __forceinline__ void tc_cp_async_ca(void* smem, const void* gmem) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], %2;\n" ::"r"(tc_smem_u32(smem)), "l"(gmem), "n"(N));
}

__device__ __forceinline__ void tc_ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(tc_smem_u32(p)));
}

__device__ __forceinline__ void tc_ldsm_x2(unsigned& r0, unsigned& r1, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(tc_smem_u32(p)));
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
__device__ __forceinline__ uint64_t tc_evict_first_policy() {
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}
__device__ __forceinline__ void tc_mbar_init(uint64_t* mbar, uint32_t arrive_count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(tc_smem_u32(mbar)), "r"(arrive_count) : "memory");
}
__device__ __forceinline__ void tc_mbar_fence_init() {
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__device__ __forceinline__ void tc_mbar_expect_tx(uint64_t* mbar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;\n"
                 :: "r"(tc_smem_u32(mbar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void tc_mbar_wait(uint64_t* mbar, uint32_t phase) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "L_wgtc_mbar_%=:\n"
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1;\n"
        "@!p bra L_wgtc_mbar_%=;\n"
        "}\n"
        :: "r"(tc_smem_u32(mbar)), "r"(phase) : "memory");
}
__device__ __forceinline__ void tc_tma_load_1d_evict(void* dst, const void* src, uint32_t bytes, uint64_t* mbar, uint64_t pol) {
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
        :: "r"(tc_smem_u32(dst)), "l"(src), "r"(bytes), "r"(tc_smem_u32(mbar)), "l"(pol) : "memory");
}

__device__ __forceinline__ void tc_mma_fp4(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1,
                                           unsigned sfa, unsigned sfb) {
    constexpr unsigned short kId = 0;
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
                   "r"(sfa), "h"(kId), "h"(kId), "r"(sfb), "h"(kId), "h"(kId));
}

template <int TERMS>
__device__ __forceinline__ void quant_subblock_16(float (&v)[16], float m0, float g, float inv_g,
                                                  uint8_t* c_base, uint8_t* s_base,
                                                  int64_t t_code_stride, int64_t t_sc_stride, int64_t b) {
    float cur_m = fmaxf(m0, 0.0f);
#pragma unroll
    for (int tm = 0; tm < TERMS; ++tm) {
        const __nv_fp8_storage_t sb = __nv_cvt_float_to_fp8(fmaxf(cur_m * inv_g * (1.0f / 6.0f), 0.0f), __NV_SATFINITE, __NV_E4M3);
        const float sd = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3)));
        const float sd_g = sd * g;
        const float raw_inv = sd_g > 0.0f ? (1.0f / sd_g) : 0.0f;
        const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;
        uint32_t w[2] = {0, 0};
        float next_m = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            unsigned short c;
            asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }"
                : "=h"(c) : "f"(v[2 * j] * inv), "f"(v[2 * j + 1] * inv));
            w[j >> 2] |= (uint32_t) (c & 0xffu) << (8 * (j & 3));
            if constexpr (TERMS > 1) {
                if (tm + 1 < TERMS) {
                    unsigned dh2;
                    asm("{ .reg .b8 t; cvt.u8.u16 t, %1; cvt.rn.f16x2.e2m1x2 %0, t; }" : "=r"(dh2) : "h"(c));
                    const float2 d = __half22float2(*reinterpret_cast<const __half2*>(&dh2));
                    v[2 * j]     -= d.x * sd_g;
                    v[2 * j + 1] -= d.y * sd_g;
                    next_m = fmaxf(next_m, fmaxf(fabsf(v[2 * j]), fabsf(v[2 * j + 1])));
                }
            }
        }
        *reinterpret_cast<uint2*>(c_base + (int64_t) tm * t_code_stride + b * 8) = make_uint2(w[0], w[1]);
        s_base[(int64_t) tm * t_sc_stride + b] = (uint8_t) sb;
        cur_m = next_m;
    }
}
#endif

// Wave 3B: Fast 1-pass 1-CTA-per-row register-cached BF16 -> TERMS-residual NVFP4 quantizer (256 threads/CTA).
// For K <= 4096 (nb <= 256, covers E=2304 & kOutRows=3072), each thread loads its 16-value sub-block ONCE into registers
// and emits all TERMS residual NVFP4 planes with ZERO second GMEM read (~8-10x faster than legacy 2-pass 4-warp quantizer).
template <int TERMS>
__global__ void __launch_bounds__(256)
wgemm_quant_bf16_to_nvfp4_fast_kernel(const QuantNvfp4Batch q, int T, int64_t K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    __shared__ float sm_max[8];
    pdl_wait();
    const int u = (int) blockIdx.y;
    const int row = (int) blockIdx.x;
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint16_t* xr = q.src[u] + (int64_t) row * K;
    const int64_t nb = K >> 4;
    const int64_t half_k = K >> 1;
    const int64_t t_code_stride = (int64_t) T * half_k;
    const int64_t t_sc_stride = (int64_t) T * nb;
    uint8_t* c_base = q.codes[u] + (int64_t) row * half_k;
    uint8_t* s_base = q.scales[u] + (int64_t) row * nb;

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
        float v[16];
        float m0 = 0.0f;
        if (tid < nb) {
            const uint4 u0 = *reinterpret_cast<const uint4*>(xr + (int64_t) tid * 16);
            const uint4 u1 = *reinterpret_cast<const uint4*>(xr + (int64_t) tid * 16 + 8);
            const uint32_t hw[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hw[i]));
                v[2 * i] = f.x;
                v[2 * i + 1] = f.y;
                m0 = fmaxf(m0, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
        pdl_launch_dependents();
        const float amax = block_amax(m0);
        const float g = amax * (1.0f / (6.0f * 448.0f));
        if (tid == 0) q.gs[u][row] = g;
        const float raw_inv_g = g > 0.0f ? (1.0f / g) : 0.0f;
        const float inv_g = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;
        if (tid < nb) {
            quant_subblock_16<TERMS>(v, m0, g, inv_g, c_base, s_base, t_code_stride, t_sc_stride, (int64_t) tid);
        }
        return;
    }

    // Fallback for K > 4096 (256 threads strided across nb sub-blocks)
    float amax = 0.0f;
    for (int64_t b = tid; b < nb; b += 256) {
        const uint4 u0 = *reinterpret_cast<const uint4*>(xr + b * 16);
        const uint4 u1 = *reinterpret_cast<const uint4*>(xr + b * 16 + 8);
        const uint32_t hw[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hw[i]));
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    const float g = block_amax(amax) * (1.0f / (6.0f * 448.0f));
    if (tid == 0) q.gs[u][row] = g;
    const float raw_inv_g = g > 0.0f ? (1.0f / g) : 0.0f;
    const float inv_g = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;
    for (int64_t b = tid; b < nb; b += 256) {
        const uint4 u0 = *reinterpret_cast<const uint4*>(xr + b * 16);
        const uint4 u1 = *reinterpret_cast<const uint4*>(xr + b * 16 + 8);
        const uint32_t hw[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
        float v[16];
        float m0 = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hw[i]));
            v[2 * i] = f.x;
            v[2 * i + 1] = f.y;
            m0 = fmaxf(m0, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
        quant_subblock_16<TERMS>(v, m0, g, inv_g, c_base, s_base, t_code_stride, t_sc_stride, b);
    }
    pdl_launch_dependents();
#endif
}

template <int BK>
__device__ __forceinline__ int tc_swz(int r, int q) {
    if constexpr (BK == 128) return (q ^ ((r >> 1) & 3)) << 4;
    else return (q ^ ((r >> 2) & 1)) << 4;   // BK == 64 (32B/row, 2 x 16B vecs): 0 bank conflicts on ldmatrix!
}

// Unified templated SM120 NVFP4-TC dense GEMM:
//   - TERMS in {2, 3} (NVFP4-2 or NVFP4-3)
//   - BT in {32, 64, 128} tokens per CTA
//   - BK in {64, 128} K values per stage
//   - TW in {1, 2} token-warps (total threads = 128 * TW = 4 row-warps x TW token-warps)
template <int TERMS, int BT, int BK, int ST, int TW, int MIN_CTA>
__global__ void __launch_bounds__(128 * TW, MIN_CTA) wgemm_nvfp4_tc_kernel(const Args a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    static_assert(BK == 64 || BK == 128, "BK must be 64 or 128");
    static_assert(TW == 1 || TW == 2, "TW must be 1 or 2");
    static_assert((BT / TW) % 8 == 0, "tokens per warp must be multiple of 8");
    constexpr int kThreads = 128 * TW;
    constexpr int kK64 = BK / 64;
    constexpr int kVecs = BK / 32;        // 16B vectors per row per stage (2 for BK=64, 4 for BK=128)
    constexpr int kTokPerWarp = BT / TW;
    constexpr int kNTW = kTokPerWarp / 8; // 8-token MMA tiles per warp (4 for BT=32, 8 for BT=64 or BT=128/TW=2)

    extern __shared__ __align__(128) uint8_t smem_raw[];
    static_assert(sizeof(Nvfp4TcSmemT<TERMS, BT, BK, ST>) >= sizeof(Nvfp4TcEpiSmem<BT>),
                  "Nvfp4TcSmemT must be at least as large as Nvfp4TcEpiSmem");
    auto& sh = *reinterpret_cast<Nvfp4TcSmemT<TERMS, BT, BK, ST>*>(smem_raw);

    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
    const int rw = warp & 3;       // row-warp 0..3 (16 rows each -> 64 rows)
    const int tw = warp >> 2;      // token-warp 0..TW-1
    const int tok_tiles = (a.T + BT - 1) / BT;
    const int tok_tile = (int) blockIdx.x % tok_tiles;
    const int row_tile = (int) blockIdx.x / tok_tiles;
    if (row_tile >= a.tiles) return;

    int mi = 0;
    while (mi + 1 < a.n && row_tile >= a.tile0[mi + 1]) ++mi;
    const int64_t row0 = (int64_t) (row_tile - a.tile0[mi]) * kBR;
    const int64_t rows = a.rows[mi];
    const int64_t vrows = a.valid_rows[mi];
    const int64_t K = a.K;
    const int64_t half_k = K >> 1;
    const int64_t nb = K >> 4;
    const int ktiles = (int) (K / BK);
    const int tok0 = tok_tile * BT;
    const int live_t = min(BT, a.T - tok0);

    const uint8_t* W = a.w[mi];
    const uint8_t* WS = a.sp[mi];
    const uint8_t* AC_base = a.act_q[mi];
    const uint8_t* AS_base = a.act_qs[mi];
    const int64_t ac_stride = (int64_t) a.T * half_k;
    const int64_t as_stride = (int64_t) a.T * nb;
    const float* GS = a.act_sc[mi];
    const int64_t tbase = (row0 >> 7) * (K >> 6);
    const int quart = (int) ((row0 & 127) >> 5) * 4;

    const bool use_tma_w = (a.evict_w != 0);
    const uint64_t evict_pol = use_tma_w ? tc_evict_first_policy() : 0ull;
    constexpr int kWarps = 4 * TW;
    constexpr int kRowsPerWarp = kBR / kWarps;
    static_assert(kBR % kWarps == 0, "kBR splits evenly across warps");
    uint32_t mbar_phase[ST];
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_phase[s] = 0u;
    if (use_tma_w) {
        if (tid < ST) tc_mbar_init(&sh.mbar[tid], (uint32_t) kWarps);
        tc_mbar_fence_init();
        __syncthreads();
    }

    auto issue_w = [&](int stage, int kt) {
        if (use_tma_w) {
            if (lane == 0) {
                tc_mbar_expect_tx(&sh.mbar[stage], (uint32_t) (kRowsPerWarp * (BK / 2)));
                const int r0_w = warp * kRowsPerWarp;
#pragma unroll
                for (int i = 0; i < kRowsPerWarp; ++i) {
                    const int r = r0_w + i;
                    const int64_t row = min(row0 + r, rows - 1);
                    tc_tma_load_1d_evict(&sh.w_codes[stage][r][0],
                                         W + row * half_k + (int64_t) kt * (BK / 2),
                                         (uint32_t) (BK / 2), &sh.mbar[stage], evict_pol);
                }
            }
        } else {
            constexpr int kWVecs = kBR * kVecs;
#pragma unroll
            for (int p = tid; p < kWVecs; p += kThreads) {
                const int r = p / kVecs, q = p - r * kVecs;
                const int64_t row = min(row0 + r, rows - 1);
                cp_async<16>(&sh.w_codes[stage][r][tc_swz<BK>(r, q)],
                             W + row * half_k + (int64_t) kt * (BK / 2) + q * 16, false);
            }
        }
        constexpr int kWSVecs = kK64 * 32;
        if (tid < kWSVecs) {
            const int kb = tid >> 5, l = tid & 31;
            cp_async<8>(&sh.w_scales[stage][kb][l * 8],
                        WS + (tbase + (int64_t) kt * kK64 + kb) * 512 + l * 16 + quart);
        }
    };

    auto issue_a = [&](int stage, int kt) {
        constexpr int kPerTerm = BT * kVecs;
        constexpr int kAVecs = TERMS * kPerTerm;
#pragma unroll
        for (int p = tid; p < kAVecs; p += kThreads) {
            const int tm = p / kPerTerm;
            const int rem = p - tm * kPerTerm;
            const int t = rem / kVecs, q = rem - t * kVecs;
            const int64_t col = min((int64_t) (tok0 + t), (int64_t) (a.T - 1));
            const uint8_t* src = AC_base + (int64_t) tm * ac_stride;
            tc_cp_async_ca<16>(&sh.a_codes[stage][tm][t][tc_swz<BK>(t, q)],
                               src + col * half_k + (int64_t) kt * (BK / 2) + q * 16);
        }
        constexpr int kASVecs = TERMS * BT;
#pragma unroll
        for (int p = tid; p < kASVecs; p += kThreads) {
            const int tm = p / BT, t = p - tm * BT;
            const int64_t col = min((int64_t) (tok0 + t), (int64_t) (a.T - 1));
            const uint8_t* sc_src = AS_base + (int64_t) tm * as_stride;
            tc_cp_async_ca<kK64 * 4>(&sh.a_scales[stage][tm][t][0], sc_src + col * nb + (int64_t) kt * (kK64 * 4));
        }
    };

#pragma unroll
    for (int s = 0; s < ST - 1; ++s) {
        if (s < ktiles) issue_w(s, s);
    }
    cp_commit();
    pdl_wait();
    pdl_launch_dependents();

#pragma unroll
    for (int s = 0; s < ST - 1; ++s) {
        if (s < ktiles) issue_a(s, s);
        cp_commit();
    }

    const int am = lane >> 3;
    const int a_row_off = (lane & 7) + ((am & 1) << 3);
    const int a_col_q = (am >> 1) & 1;
    const int b_row_off = lane & 7;
    const int b_col_q = (lane >> 3) & 1;
    const int sfa_row = rw * 16 + (((lane & 1) << 3) | (lane >> 2));
    const int sfb_row = lane >> 2;
    const int tw_tok0 = tw * kTokPerWarp;

    float acc[kNTW][4];
#pragma unroll
    for (int t = 0; t < kNTW; ++t) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.0f;

    for (int kt = 0; kt < ktiles; ++kt) {
        const int stage = kt % ST;
        if (kt + ST - 1 < ktiles) {
            const int nst = (kt + ST - 1) % ST;
            issue_w(nst, kt + ST - 1);
            issue_a(nst, kt + ST - 1);
        }
        cp_commit();
        if (use_tma_w) {
            tc_mbar_wait(&sh.mbar[stage], mbar_phase[stage]);
            mbar_phase[stage] ^= 1u;
        }
        cp_wait<ST - 1>();
        __syncthreads();

        const int w_r = rw * 16 + a_row_off;
#pragma unroll
        for (int k64 = 0; k64 < kK64; ++k64) {
            const int w_q = k64 * 2 + a_col_q;
            unsigned wf[4];
            const int w_off = use_tma_w ? (w_q << 4) : tc_swz<BK>(w_r, w_q);
            tc_ldsm_x4(wf[0], wf[1], wf[2], wf[3], &sh.w_codes[stage][w_r][w_off]);
            const unsigned sfa = *reinterpret_cast<const unsigned*>(
                &sh.w_scales[stage][k64][(sfa_row & 31) * 8 + (sfa_row >> 5) * 4]);
            const int a_q = k64 * 2 + b_col_q;
#pragma unroll
            for (int tm = 0; tm < TERMS; ++tm) {
#pragma unroll
                for (int t = 0; t < kNTW; ++t) {
                    const int ar = tw_tok0 + t * 8 + b_row_off;
                    unsigned b0, b1;
                    tc_ldsm_x2(b0, b1, &sh.a_codes[stage][tm][ar][tc_swz<BK>(ar, a_q)]);
                    const unsigned sfb = *reinterpret_cast<const unsigned*>(
                        &sh.a_scales[stage][tm][tw_tok0 + t * 8 + sfb_row][k64 * 4]);
                    tc_mma_fp4(acc[t], wf, b0, b1, sfa, sfb);
                }
            }
        }
        __syncthreads();
    }
    cp_wait<0>();
    __syncthreads();

    auto& epi = *reinterpret_cast<Nvfp4TcEpiSmem<BT>*>(smem_raw);
    for (int i = tid; i < BT; i += kThreads) epi.gs[i] = (i < live_t) ? GS[tok0 + i] : 0.0f;
    __syncthreads();

    const float w_sc = a.scale[mi] ? *a.scale[mi] : 1.0f;
    const int64_t ld = a.ld_y[mi];
    if (a.epi == (int) Epilogue::Argmax) {
        const float ninf = __int_as_float(0xff800000);
#pragma unroll
        for (int t = 0; t < kNTW; ++t) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int col_l = tw_tok0 + t * 8 + 2 * c + e;
                const float alpha = __fmul_rn(w_sc, epi.gs[col_l]);
                float bv = ninf;
                int32_t bi = 0x7fffffff;
                if (col_l < live_t) {
                    const int64_t r0 = row0 + rw * 16 + g;
                    const int64_t r1 = r0 + 8;
                    if (r0 < vrows) {
                        float v0 = __fmul_rn(acc[t][e], alpha);
                        if (a.softcap > 0.0f) v0 = a.softcap * tanhf(v0 * a.inv_softcap);
                        bv = v0;
                        bi = (int32_t) r0;
                    }
                    if (r1 < vrows) {
                        float v1 = __fmul_rn(acc[t][2 + e], alpha);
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
            const int64_t r = row0 + rw * 16 + g + 8 * (j >> 1);
            if (col_l >= live_t || r >= vrows) continue;
            const int64_t cg = tok0 + col_l;
            const float alpha = __fmul_rn(w_sc, epi.gs[col_l]);
            if (a.epi == (int) Epilogue::AddBf16) {
                uint16_t* d16 = a.y16[mi] + cg * ld + r;
                *d16 = __bfloat16_as_ushort(
                    __float2bfloat16_rn(__fadd_rn(__bfloat162float(__ushort_as_bfloat16(*d16)), __fmul_rn(acc[t][j], alpha))));
                continue;
            }
            float* dst = a.y[mi] + cg * ld + r;
            float v = __fmul_rn(acc[t][j], alpha);
            if (a.softcap > 0.0f) v = a.softcap * tanhf(v * a.inv_softcap);
            if (a.epi == (int) Epilogue::Add) *dst += v;
            else *dst = v;
        }
    }
#endif
}

template <int TERMS, int BT, int BK, int ST, int TW, int MIN_CTA>
Kernel make_nvfp4_tc_kernel() {
    Kernel k;
    k.fn = wgemm_nvfp4_tc_kernel<TERMS, BT, BK, ST, TW, MIN_CTA>;
    k.threads = 128 * TW;
    k.smem = (int) sizeof(Nvfp4TcSmemT<TERMS, BT, BK, ST>);
    k.rs = kBR;
    k.ch = BK;
    k.nm = 1;
    return k;
}

}  // namespace

void quantize_bf16_to_nvfp4_fast(int terms, int n_unique, const uint16_t* const* src, uint8_t* const* codes,
                                 uint8_t* const* scales, float* const* gs, int T, int64_t K, cudaStream_t stream) {
    if (n_unique <= 0 || T <= 0) return;
    QuantNvfp4Batch qb{};
    for (int i = 0; i < n_unique; ++i) {
        qb.src[i] = src[i];
        qb.codes[i] = codes[i];
        qb.scales[i] = scales[i];
        qb.gs[i] = gs[i];
    }
    if (terms >= 3) {
        launch_pdl(wgemm_quant_bf16_to_nvfp4_fast_kernel<3>, dim3((unsigned) T, (unsigned) n_unique), dim3(256), 0, stream, qb, T, K);
    } else {
        launch_pdl(wgemm_quant_bf16_to_nvfp4_fast_kernel<2>, dim3((unsigned) T, (unsigned) n_unique), dim3(256), 0, stream, qb, T, K);
    }
}

void quantize_bf16_to_nvfp4_two(int n_unique, const uint16_t* const* src, uint8_t* const* codes, uint8_t* const* scales,
                                float* const* gs, int T, int64_t K, cudaStream_t stream) {
    quantize_bf16_to_nvfp4_fast(2, n_unique, src, codes, scales, gs, T, K, stream);
}

const Kernel& nvfp4_tc(int terms, int bt) {
    static const Kernel k2_16  = make_nvfp4_tc_kernel<2, 16,  128, 3, 1, 4>();
    static const Kernel k2_32  = make_nvfp4_tc_kernel<2, 32,  128, 3, 1, 3>();
    static const Kernel k2_64  = make_nvfp4_tc_kernel<2, 64,   64, 4, 1, 3>();
    static const Kernel k2_128 = make_nvfp4_tc_kernel<2, 128,  64, 3, 2, 2>();
    static const Kernel k3_16  = make_nvfp4_tc_kernel<3, 16,   64, 4, 1, 4>();
    static const Kernel k3_32  = make_nvfp4_tc_kernel<3, 32,   64, 4, 1, 3>();
    static const Kernel k3_64  = make_nvfp4_tc_kernel<3, 64,   64, 3, 1, 3>();
    static const Kernel k3_128 = make_nvfp4_tc_kernel<3, 128,  64, 3, 2, 2>();
    if (terms >= 3) return bt >= 128 ? k3_128 : bt >= 64 ? k3_64 : bt >= 32 ? k3_32 : k3_16;
    return bt >= 128 ? k2_128 : bt >= 64 ? k2_64 : bt >= 32 ? k2_32 : k2_16;
}

const Kernel& nvfp4_two_tc() { return nvfp4_tc(2, 32); }

}  // namespace basalt::kernels::wgemm::detail
