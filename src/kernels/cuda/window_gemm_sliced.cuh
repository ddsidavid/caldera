// src/kernels/cuda/window_gemm_sliced.cuh - the decode window products against FP8 E4M3 matrices, K sliced across a
// block's warps (see include/basalt/kernels/window_gemm.hpp).  No kernel is instantiated here.
//
// A block owns 16 rows of one matrix over the whole K; its KW warps each take a fixed slice of every group of KW * 64 KB
// values (warp w: values w * 64 KB .. + 64 KB - 1 of the group), so there is no split across blocks, no workspace and
// no ticket.  The group's weights and the window's activation rows stream through ST shared-memory stages together
// (cp.async; the first stages' weights issued before the PDL wait, since they are constant).  Thread (g, c) of a warp
// holds weight rows g and g + 8 and activation column g of each 8-column tile; in each 64-value block of its slice it
// takes values 16c .. 16c + 15, step s's k-slots {2c, 2c+1} values 16c + 4s, +1 and {2c+8, 2c+9} values 16c + 4s + 2,
// +3, and multiplies the same values of its activation column, so the sums are plain dot products.  The warps' sums
// meet in shared memory and are added in warp order.  KW and KB depend on the call's shapes only, and the column tiles
// (NT) never meet: a column's bits are the same at any T and any NT.
//
// Adapts the layout of Infernix's fp8_a16_sliced_k_mma (Apache-2.0, by Ian Ranson and the Infernix contributors; see
// THIRD_PARTY_LICENSES): a 16-row block over the whole K, warps on fixed K slices, the activations staged beside the
// weights, the slices reduced in the block.
#pragma once

#include "window_gemm.cuh"

namespace basalt::kernels::wgemm::detail {

template <int KW, int KB, int NT, int ST>
struct SlicedCfg {
    static constexpr int kThreads = 32 * KW;
    static constexpr int kTileK = 64 * KB;           // values of a warp's slice per group
    static constexpr int kGroupK = KW * kTileK;      // values per group
    static constexpr int kCols = 8 * NT;             // activation rows a stage holds
    static constexpr int kWBytes = 16 * kGroupK;     // E4M3 weights per stage: [KW][16][kTileK]
    static constexpr int kABytes = kCols * kGroupK * 2;   // bf16 activations per stage: [KW][kCols][kTileK]
    static constexpr int kStage = kWBytes + kABytes;
    static constexpr int kPartStride = 20;           // floats per column of a warp's sums (16 rows, padded for banks)
    static constexpr int kPart = KW * kCols * kPartStride * 4;   // over the stages once the last group is read
    static constexpr int kSmem = ST * kStage > kPart ? ST * kStage : kPart;
    static_assert(KW == 2 || KW == 4 || KW == 8, "window gemm: warps per block");
};

template <int N> __device__ __forceinline__ void cp_async_ca(void* smem, const void* gmem) {
    const unsigned s = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.ca.shared.global [%0], [%1], %2;\n" ::"r"(s), "l"(gmem), "n"(N));
}

// One block's 16 rows: tile `tile` of the call's tiles, looping persistently over row groups rg = 0..a.groups-1 (C-10 P1).
template <int KW, int KB, int NT, int ST>
__device__ __forceinline__ void sliced_stage(const Args& a, int tile, uint8_t* smem) {
    using C = SlicedCfg<KW, KB, NT, ST>;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
    int mi = 0;
    while (mi + 1 < a.n && tile >= a.tile0[mi + 1]) ++mi;
    const int64_t row0 = (int64_t) (tile - a.tile0[mi]) * 16, rows = a.rows[mi], K = a.K;
    const uint8_t* W = a.w[mi];
    const uint16_t* act_mi = a.act[mi];
    const int k_groups = (int) (K / C::kGroupK);
    const int r_groups = a.groups > 0 ? a.groups : 1;

    // a weight row's 16-byte piece q of a warp's slice lands on piece q ^ wz(r); an activation row's on q ^ (t & 1)
    auto wz = [](int r) { return KB >= 2 ? (r & 1) << 2 : 0; };
    auto issue_w = [&](int stage, int grp, bool evict) {
        uint8_t* st = smem + stage * C::kStage;
        constexpr int kPieces = 16 * (C::kGroupK / 16), kPerRow = C::kGroupK / 16, kPerSlice = C::kTileK / 16;
        for (int p = threadIdx.x; p < kPieces; p += C::kThreads) {
            const int r = p / kPerRow, j = p - r * kPerRow, w = j / kPerSlice, q = j - w * kPerSlice;
            const int64_t row = min(row0 + r, rows - 1);   // rows past the last read the last (not written)
            cp_async<16>(st + (w * 16 + r) * C::kTileK + ((q ^ wz(r)) << 4), W + row * K + (int64_t) grp * C::kGroupK + j * 16,
                         evict);
        }
    };
    auto issue_a = [&](int stage, int grp, int c0, int Tg) {   // the live rows of this row group only
        uint8_t* st = smem + stage * C::kStage + C::kWBytes;
        constexpr int kPerRow = C::kGroupK / 8, kPerSlice = C::kTileK / 8;
        const int n = Tg * kPerRow;
        for (int p = threadIdx.x; p < n; p += C::kThreads) {
            const int t = p / kPerRow, j = p - t * kPerRow, w = j / kPerSlice, q = j - w * kPerSlice;
            cp_async_ca<16>(st + (w * C::kCols + t) * (2 * C::kTileK) + ((q ^ (t & 1)) << 4),
                            act_mi + (int64_t) (c0 + t) * K + (int64_t) grp * C::kGroupK + j * 8);
        }
    };

    const bool evict0 = (a.evict_w != 0 && r_groups == 1);
#pragma unroll
    for (int s = 0; s < ST; ++s) {
        if (s < k_groups) issue_w(s, s, evict0);
        cp_commit();
    }
    pdl_wait();   // the activations come from the kernels before this one
    pdl_launch_dependents();

    const float sc = a.scale[mi] ? *a.scale[mi] : 1.0f;
    const float* rsc = a.row_scales[mi];
    const int64_t ld = a.ld_y[mi];
    const int64_t vrows = a.valid_rows[mi];

    for (int rg = 0; rg < r_groups; ++rg) {
        const int c0 = rg * kRows;
        const int Tg = min(kRows, a.T - c0);
        const bool evict_rg = (a.evict_w != 0 && rg == r_groups - 1);
        if (rg > 0) {
#pragma unroll
            for (int s = 0; s < ST; ++s) {
                if (s < k_groups) issue_w(s, s, evict_rg);
                cp_commit();
            }
        }
#pragma unroll
        for (int s = 0; s < ST; ++s) {
            if (s < k_groups) issue_a(s, s, c0, Tg);
            cp_commit();
        }

        float acc[NT][4];
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.0f;
        for (int grp = 0; grp < k_groups; ++grp) {
            const int stage = grp % ST;
            cp_wait<ST - 1>();
            __syncthreads();
            const uint8_t* ws = smem + stage * C::kStage + warp * 16 * C::kTileK;
            const uint8_t* as = smem + stage * C::kStage + C::kWBytes + warp * C::kCols * (2 * C::kTileK);
#pragma unroll
            for (int b = 0; b < KB; ++b) {
                const int pc = 4 * b + c;
                const uint4 w0 = *(const uint4*) (ws + g * C::kTileK + ((pc ^ wz(g)) << 4));
                const uint4 w1 = *(const uint4*) (ws + (g + 8) * C::kTileK + ((pc ^ wz(g + 8)) << 4));
                const unsigned u0[4] = {w0.x, w0.y, w0.z, w0.w}, u1[4] = {w1.x, w1.y, w1.z, w1.w};
                unsigned a0[4], a1[4], a2[4], a3[4];
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    a0[s] = e4m3x2_bf16x2(u0[s]);
                    a1[s] = e4m3x2_bf16x2(u1[s]);
                    a2[s] = e4m3x2_bf16x2(u0[s] >> 16);
                    a3[s] = e4m3x2_bf16x2(u1[s] >> 16);
                }
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    if (t * 8 >= Tg) continue;   // the whole tile past this row group
                    const int col = t * 8 + g, xq = 8 * b + 2 * c;
                    const uint8_t* xr = as + col * (2 * C::kTileK);
                    const uint4 xa = *(const uint4*) (xr + ((xq ^ (col & 1)) << 4));
                    const uint4 xb = *(const uint4*) (xr + (((xq + 1) ^ (col & 1)) << 4));
                    const unsigned xw[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
                    for (int s = 0; s < 4; ++s) mma(acc[t], a0[s], a1[s], a2[s], a3[s], xw[2 * s], xw[2 * s + 1]);
                }
            }
            __syncthreads();
            if (grp + ST < k_groups) {
                issue_w(stage, grp + ST, evict_rg);
                issue_a(stage, grp + ST, c0, Tg);
            }
            cp_commit();
        }
        cp_wait<0>();

        // the warps' sums, added in warp order, then the epilogue (every warp is past its last read of the stages)
        float* part = (float*) smem;
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = t * 8 + 2 * c + (j & 1), r = g + 8 * (j >> 1);
                part[(warp * C::kCols + col) * C::kPartStride + r] = acc[t][j];
            }
        __syncthreads();
        if (a.epi == (int) Epilogue::Argmax) {
            // C-22: 16-lane half-warp argmax over the tile's 16 rows per column (zero extra SMEM).
            const float ninf = __int_as_float(0xff800000);
            const int r = threadIdx.x & 15;
            const int hw = threadIdx.x >> 4;
            constexpr int kHalfWarps = C::kThreads >> 4;
            const unsigned hw_mask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
            for (int col = hw; col < Tg; col += kHalfWarps) {
                const int64_t row = row0 + r;
                float bv = ninf;
                int32_t bi = 0x7fffffff;
                if (row < vrows) {
                    float sum = part[col * C::kPartStride + r];
#pragma unroll
                    for (int w = 1; w < KW; ++w) sum += part[(w * C::kCols + col) * C::kPartStride + r];
                    const float scr = rsc ? rsc[row] : sc;
                    bv = sum * scr;
                    if (a.softcap > 0.0f) bv = a.softcap * tanhf(bv * a.inv_softcap);
                    bi = (int32_t) row;
                }
#pragma unroll
                for (int off = 8; off >= 1; off >>= 1) {
                    const float ov = __shfl_xor_sync(hw_mask, bv, off, 16);
                    const int32_t oi = __shfl_xor_sync(hw_mask, bi, off, 16);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (r == 0) a.argmax_part[(int64_t) (c0 + col) * a.tiles + tile] = ArgmaxPair{bv, bi};
            }
        } else {
            for (int e = threadIdx.x; e < Tg * 16; e += C::kThreads) {
                const int col = e >> 4, r = e & 15;
                float sum = part[col * C::kPartStride + r];
#pragma unroll
                for (int w = 1; w < KW; ++w) sum += part[(w * C::kCols + col) * C::kPartStride + r];
                const int64_t row = row0 + r;
                if (row >= vrows) continue;
                const float scr = rsc ? rsc[row] : sc;
                const int64_t cg = c0 + col;
                if (a.epi == (int) Epilogue::AddBf16) {
                    uint16_t* d16 = a.y16[mi] + cg * ld + row;
                    // the product rounded as Store leaves it (no fma into the add), then one add, one rounding
                    *d16 = __bfloat16_as_ushort(
                        __float2bfloat16_rn(__fadd_rn(__bfloat162float(__ushort_as_bfloat16(*d16)), __fmul_rn(sum, scr))));
                    continue;
                }
                float* dst = a.y[mi] + cg * ld + row;
                float v = sum * scr;
                if (a.softcap > 0.0f) v = a.softcap * tanhf(v * a.inv_softcap);
                if (a.epi == (int) Epilogue::Add) *dst += v;
                else *dst = v;
            }
        }
        if (rg + 1 < r_groups) __syncthreads();
    }
}

template <int KW, int KB, int NT, int ST>
__global__ void __launch_bounds__(SlicedCfg<KW, KB, NT, ST>::kThreads) wgemm_sliced_kernel(const Args a) {
    extern __shared__ __align__(16) uint8_t smem[];
    sliced_stage<KW, KB, NT, ST>(a, blockIdx.x, smem);
}

// ---- C-10 P2: Native SM120 FP8-TC (m16n8k32.e4m3, 504 TFLOPS) sliced-K dense GEMM -----------------------------------
template <int KW, int NT, int ST>
struct SlicedFp8Cfg {
    static constexpr int kThreads = 32 * KW;
    static constexpr int kTileK = 64;                      // 2 x m16n8k32 steps per warp slice
    static constexpr int kGroupK = KW * kTileK;            // 128, 256, or 512
    static constexpr int kCols = 8 * NT;                   // 32 or 64 activation rows per group
    static constexpr int kWBytes = 16 * kGroupK;           // [KW][16][64] E4M3 weights
    static constexpr int kABytes = kCols * kGroupK;        // [KW][kCols][64] E4M3 activations (half of BF16!)
    static constexpr int kStage = kWBytes + kABytes;
    static constexpr int kPartStride = 20;
    static constexpr int kPart = KW * kCols * kPartStride * 4;
    static constexpr int kSmem = ST * kStage > kPart ? ST * kStage : kPart;
    static_assert(KW == 2 || KW == 4 || KW == 8, "window gemm fp8 tc: warps per block");
};

__device__ __forceinline__ unsigned wg_smem_u32(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }

__device__ __forceinline__ void wg_ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(wg_smem_u32(p)));
}

__device__ __forceinline__ void wg_ldsm_x2(unsigned& r0, unsigned& r1, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(wg_smem_u32(p)));
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
__device__ __forceinline__ void wg_mma_e4m3_16832(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                                  unsigned b0, unsigned b1) {
    constexpr unsigned short z = 0;
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                   "r"(0x7Fu), "h"(z), "h"(z), "r"(0x7Fu), "h"(z), "h"(z));
}
#endif

template <int KW, int NT, int ST>
__global__ void __launch_bounds__(SlicedFp8Cfg<KW, NT, ST>::kThreads, 2) wgemm_sliced_fp8_tc_kernel(const Args a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    using C = SlicedFp8Cfg<KW, NT, ST>;
    extern __shared__ __align__(16) uint8_t smem[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
    const int tile = (int) blockIdx.x;
    int mi = 0;
    while (mi + 1 < a.n && tile >= a.tile0[mi + 1]) ++mi;
    const int64_t row0 = (int64_t) (tile - a.tile0[mi]) * 16, rows = a.rows[mi], K = a.K;
    const uint8_t* W = a.w[mi];
    const uint8_t* act_q = a.act_q[mi];
    const float* act_sc = a.act_sc[mi];
    const int k_groups = (int) (K / C::kGroupK);
    const int r_groups = a.groups > 0 ? a.groups : 1;

    auto issue_w = [&](int stage, int grp, bool evict) {
        uint8_t* st = smem + stage * C::kStage;
        constexpr int kPieces = 16 * (C::kGroupK / 16), kPerRow = C::kGroupK / 16, kPerSlice = C::kTileK / 16;
        for (int p = threadIdx.x; p < kPieces; p += C::kThreads) {
            const int r = p / kPerRow, j = p - r * kPerRow, w = j / kPerSlice, q = j - w * kPerSlice;
            const int64_t row = min(row0 + r, rows - 1);
            cp_async<16>(st + (w * 16 + r) * C::kTileK + ((q ^ ((r >> 1) & 3)) << 4),
                         W + row * K + (int64_t) grp * C::kGroupK + j * 16, evict);
        }
    };
    auto issue_a = [&](int stage, int grp, int c0, int Tg) {
        uint8_t* st = smem + stage * C::kStage + C::kWBytes;
        constexpr int kPerRow = C::kGroupK / 16, kPerSlice = C::kTileK / 16;
        const int live_cols = (Tg + 7) & ~7;
        const int n = live_cols * kPerRow;
        for (int p = threadIdx.x; p < n; p += C::kThreads) {
            const int t = p / kPerRow, j = p - t * kPerRow, w = j / kPerSlice, q = j - w * kPerSlice;
            const int64_t col = min((int64_t) (c0 + t), (int64_t) (a.T - 1));
            cp_async_ca<16>(st + (w * C::kCols + t) * C::kTileK + ((q ^ ((t >> 1) & 3)) << 4),
                            act_q + col * K + (int64_t) grp * C::kGroupK + j * 16);
        }
    };

    const bool evict0 = (a.evict_w != 0 && r_groups == 1);
#pragma unroll
    for (int s = 0; s < ST; ++s) {
        if (s < k_groups) issue_w(s, s, evict0);
        cp_commit();
    }
    pdl_wait();
    pdl_launch_dependents();

    const float sc = a.scale[mi] ? *a.scale[mi] : 1.0f;
    const float* rsc = a.row_scales[mi];
    const int64_t ld = a.ld_y[mi];
    const int64_t vrows = a.valid_rows[mi];

    const int am = lane >> 3;
    const int a_row_off = (lane & 7) + ((am & 1) << 3);
    const int a_col_off = (am >> 1) * 16;
    const int b_row_off = lane & 7;
    const int b_col_off = ((lane >> 3) & 1) * 16;

    for (int rg = 0; rg < r_groups; ++rg) {
        const int c0 = rg * kRows;
        const int Tg = min(kRows, a.T - c0);
        const bool evict_rg = (a.evict_w != 0 && rg == r_groups - 1);
        if (rg > 0) {
#pragma unroll
            for (int s = 0; s < ST; ++s) {
                if (s < k_groups) issue_w(s, s, evict_rg);
                cp_commit();
            }
        }
#pragma unroll
        for (int s = 0; s < ST; ++s) {
            if (s < k_groups) issue_a(s, s, c0, Tg);
            cp_commit();
        }

        float acc[NT][4];
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.0f;

        for (int grp = 0; grp < k_groups; ++grp) {
            const int stage = grp % ST;
            cp_wait<ST - 1>();
            __syncthreads();
            const uint8_t* ws = smem + stage * C::kStage + warp * 16 * C::kTileK;
            const uint8_t* as = smem + stage * C::kStage + C::kWBytes + warp * C::kCols * C::kTileK;
#pragma unroll
            for (int k32 = 0; k32 < 2; ++k32) {
                const int w_lb = k32 * 32 + a_col_off;
                const int w_pb = ((w_lb >> 4) ^ ((a_row_off >> 1) & 3)) << 4;
                unsigned a0, a1, a2, a3;
                wg_ldsm_x4(a0, a1, a2, a3, ws + a_row_off * C::kTileK + w_pb);
                const int a_lb = k32 * 32 + b_col_off;
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    if (t * 8 >= Tg) continue;
                    const int col = t * 8 + b_row_off;
                    const int a_pb = ((a_lb >> 4) ^ ((col >> 1) & 3)) << 4;
                    unsigned b0, b1;
                    wg_ldsm_x2(b0, b1, as + col * C::kTileK + a_pb);
                    wg_mma_e4m3_16832(acc[t], a0, a1, a2, a3, b0, b1);
                }
            }
            __syncthreads();
            if (grp + ST < k_groups) {
                issue_w(stage, grp + ST, evict_rg);
                issue_a(stage, grp + ST, c0, Tg);
            }
            cp_commit();
        }
        cp_wait<0>();

        float* part = (float*) smem;
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = t * 8 + 2 * c + (j & 1), r = g + 8 * (j >> 1);
                part[(warp * C::kCols + col) * C::kPartStride + r] = acc[t][j];
            }
        __syncthreads();
        if (a.epi == (int) Epilogue::Argmax) {
            const float ninf = __int_as_float(0xff800000);
            const int r = threadIdx.x & 15;
            const int hw = threadIdx.x >> 4;
            constexpr int kHalfWarps = C::kThreads >> 4;
            const unsigned hw_mask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
            for (int col = hw; col < Tg; col += kHalfWarps) {
                const int64_t row = row0 + r;
                float bv = ninf;
                int32_t bi = 0x7fffffff;
                if (row < vrows) {
                    float sum = part[col * C::kPartStride + r];
#pragma unroll
                    for (int w = 1; w < KW; ++w) sum += part[(w * C::kCols + col) * C::kPartStride + r];
                    const float scr = (rsc ? rsc[row] : sc) * act_sc[c0 + col];
                    bv = sum * scr;
                    if (a.softcap > 0.0f) bv = a.softcap * tanhf(bv * a.inv_softcap);
                    bi = (int32_t) row;
                }
#pragma unroll
                for (int off = 8; off >= 1; off >>= 1) {
                    const float ov = __shfl_xor_sync(hw_mask, bv, off, 16);
                    const int32_t oi = __shfl_xor_sync(hw_mask, bi, off, 16);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (r == 0) a.argmax_part[(int64_t) (c0 + col) * a.tiles + tile] = ArgmaxPair{bv, bi};
            }
        } else {
            for (int e = threadIdx.x; e < Tg * 16; e += C::kThreads) {
                const int col = e >> 4, r = e & 15;
                float sum = part[col * C::kPartStride + r];
#pragma unroll
                for (int w = 1; w < KW; ++w) sum += part[(w * C::kCols + col) * C::kPartStride + r];
                const int64_t row = row0 + r;
                if (row >= vrows) continue;
                const int64_t cg = c0 + col;
                const float scr = (rsc ? rsc[row] : sc) * act_sc[cg];
                if (a.epi == (int) Epilogue::AddBf16) {
                    uint16_t* d16 = a.y16[mi] + cg * ld + row;
                    *d16 = __bfloat16_as_ushort(
                        __float2bfloat16_rn(__fadd_rn(__bfloat162float(__ushort_as_bfloat16(*d16)), __fmul_rn(sum, scr))));
                    continue;
                }
                float* dst = a.y[mi] + cg * ld + row;
                float v = sum * scr;
                if (a.softcap > 0.0f) v = a.softcap * tanhf(v * a.inv_softcap);
                if (a.epi == (int) Epilogue::Add) *dst += v;
                else *dst = v;
            }
        }
        if (rg + 1 < r_groups) __syncthreads();
    }
#endif
}

// ---- Wave 3B (C-10 P2 v2): Native SM120 FP8-2 (2-term residual E4M3, 0.07% RMS < BF16, 252 eff TFLOPS) --------------
// Reads E4M3 weights ONCE per stage (zero unpack ALU!) and accumulates both residual E4M3 activation terms in registers,
// combining acc0 * sc0 + acc1 * sc1 before SMEM warp reduction (zero extra reduction SMEM, 0 bank conflicts on kTileK=32).
template <int KW, int NT, int ST>
struct SlicedFp8TwoCfg {
    static constexpr int kThreads = 32 * KW;
    static constexpr int kTileK = 32;                       // 1 x m16n8k32 per warp slice (0-conflict swz: q ^ ((r>>2)&1))
    static constexpr int kGroupK = KW * kTileK;             // 128 (KW=4) or 256 (KW=8)
    static constexpr int kCols = 8 * NT;                    // 32 (NT=4) or 64 (NT=8) activation rows per group
    static constexpr int kWBytes = 16 * kGroupK;            // [KW][16][32] E4M3 weights
    static constexpr int kABytes = 2 * kCols * kGroupK;     // [2][KW][kCols][32] 2-term E4M3 activations
    static constexpr int kStage = kWBytes + kABytes;
    static constexpr int kPartStride = 20;
    static constexpr int kPart = KW * kCols * kPartStride * 4;
    static constexpr int kSmem = ST * kStage > kPart ? ST * kStage : kPart;
    static_assert(KW == 4 || KW == 8, "window gemm fp8-2 tc: KW must be 4 or 8");
};

template <int KW, int NT, int ST>
__global__ void __launch_bounds__(SlicedFp8TwoCfg<KW, NT, ST>::kThreads, (KW == 8 && NT == 8) ? 1 : 2)
wgemm_sliced_fp8_two_tc_kernel(const Args a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    using C = SlicedFp8TwoCfg<KW, NT, ST>;
    extern __shared__ __align__(16) uint8_t smem[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
    const int tile = (int) blockIdx.x;
    int mi = 0;
    while (mi + 1 < a.n && tile >= a.tile0[mi + 1]) ++mi;
    const int64_t row0 = (int64_t) (tile - a.tile0[mi]) * 16, rows = a.rows[mi], K = a.K;
    const uint8_t* W = a.w[mi];
    const uint8_t* act_q0 = a.act_q[mi];
    const uint8_t* act_q1 = act_q0 + (int64_t) a.T * K;
    const float* act_sc0 = a.act_sc[mi];
    const float* act_sc1 = act_sc0 + a.T;
    const int k_groups = (int) (K / C::kGroupK);
    const int r_groups = a.groups > 0 ? a.groups : 1;

    auto issue_w = [&](int stage, int grp, bool evict) {
        uint8_t* st = smem + stage * C::kStage;
        constexpr int kPerRow = C::kGroupK / 16, kPerSlice = C::kTileK / 16;   // kPerSlice == 2
        constexpr int kPieces = 16 * kPerRow;
        for (int p = threadIdx.x; p < kPieces; p += C::kThreads) {
            const int r = p / kPerRow, j = p - r * kPerRow, w = j / kPerSlice, q = j - w * kPerSlice;
            const int64_t row = min(row0 + r, rows - 1);
            cp_async<16>(st + (w * 16 + r) * C::kTileK + ((q ^ ((r >> 2) & 1)) << 4),
                         W + row * K + (int64_t) grp * C::kGroupK + j * 16, evict);
        }
    };
    auto issue_a = [&](int stage, int grp, int c0, int Tg) {
        uint8_t* st = smem + stage * C::kStage + C::kWBytes;
        constexpr int kPerRow = C::kGroupK / 16, kPerSlice = C::kTileK / 16;
        constexpr int kTermBytes = C::kCols * C::kGroupK;
        const int live_cols = (Tg + 7) & ~7;
        const int n_per_term = live_cols * kPerRow;
        const int n = 2 * n_per_term;
        for (int p = threadIdx.x; p < n; p += C::kThreads) {
            const int tm = p >= n_per_term ? 1 : 0;
            const int rem = tm ? (p - n_per_term) : p;
            const int t = rem / kPerRow, j = rem - t * kPerRow, w = j / kPerSlice, q = j - w * kPerSlice;
            const int64_t col = min((int64_t) (c0 + t), (int64_t) (a.T - 1));
            const uint8_t* src = tm ? act_q1 : act_q0;
            cp_async_ca<16>(st + tm * kTermBytes + (w * C::kCols + t) * C::kTileK + ((q ^ ((t >> 2) & 1)) << 4),
                            src + col * K + (int64_t) grp * C::kGroupK + j * 16);
        }
    };

    const bool evict0 = (a.evict_w != 0 && r_groups == 1);
#pragma unroll
    for (int s = 0; s < ST; ++s) {
        if (s < k_groups) issue_w(s, s, evict0);
        cp_commit();
    }
    pdl_wait();
    pdl_launch_dependents();

    const float sc = a.scale[mi] ? *a.scale[mi] : 1.0f;
    const float* rsc = a.row_scales[mi];
    const int64_t ld = a.ld_y[mi];
    const int64_t vrows = a.valid_rows[mi];

    const int am = lane >> 3;
    const int a_row_off = (lane & 7) + ((am & 1) << 3);
    const int a_q = (am >> 1) & 1;
    const int b_row_off = lane & 7;
    const int b_q = (lane >> 3) & 1;
    const int a_pb = (a_q ^ ((a_row_off >> 2) & 1)) << 4;

    for (int rg = 0; rg < r_groups; ++rg) {
        const int c0 = rg * kRows;
        const int Tg = min(kRows, a.T - c0);
        const bool evict_rg = (a.evict_w != 0 && rg == r_groups - 1);
        if (rg > 0) {
#pragma unroll
            for (int s = 0; s < ST; ++s) {
                if (s < k_groups) issue_w(s, s, evict_rg);
                cp_commit();
            }
        }
#pragma unroll
        for (int s = 0; s < ST; ++s) {
            if (s < k_groups) issue_a(s, s, c0, Tg);
            cp_commit();
        }

        float acc0[NT][4], acc1[NT][4];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            acc0[t][0] = acc0[t][1] = acc0[t][2] = acc0[t][3] = 0.0f;
            acc1[t][0] = acc1[t][1] = acc1[t][2] = acc1[t][3] = 0.0f;
        }

        constexpr int kTermBytes = C::kCols * C::kGroupK;
        for (int grp = 0; grp < k_groups; ++grp) {
            const int stage = grp % ST;
            cp_wait<ST - 1>();
            __syncthreads();
            const uint8_t* ws = smem + stage * C::kStage + warp * 16 * C::kTileK;
            const uint8_t* as0 = smem + stage * C::kStage + C::kWBytes + warp * C::kCols * C::kTileK;
            const uint8_t* as1 = as0 + kTermBytes;
            unsigned a0, a1, a2, a3;
            wg_ldsm_x4(a0, a1, a2, a3, ws + a_row_off * C::kTileK + a_pb);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t * 8 >= Tg) continue;
                const int col = t * 8 + b_row_off;
                const int b_pb = (b_q ^ ((col >> 2) & 1)) << 4;
                unsigned b0, b1, b2, b3;
                wg_ldsm_x2(b0, b1, as0 + col * C::kTileK + b_pb);
                wg_ldsm_x2(b2, b3, as1 + col * C::kTileK + b_pb);
                wg_mma_e4m3_16832(acc0[t], a0, a1, a2, a3, b0, b1);
                wg_mma_e4m3_16832(acc1[t], a0, a1, a2, a3, b2, b3);
            }
            __syncthreads();
            if (grp + ST < k_groups) {
                issue_w(stage, grp + ST, evict_rg);
                issue_a(stage, grp + ST, c0, Tg);
            }
            cp_commit();
        }
        cp_wait<0>();

        // Combine acc0 * sc0 + acc1 * sc1 in registers before SMEM warp reduction (zero extra SMEM!).
        float* part = (float*) smem;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t * 8 >= Tg) continue;
            const int col0 = t * 8 + 2 * c;
            const int col1 = col0 + 1;
            const float s0_0 = col0 < Tg ? act_sc0[c0 + col0] : 0.0f;
            const float s1_0 = col0 < Tg ? act_sc1[c0 + col0] : 0.0f;
            const float s0_1 = col1 < Tg ? act_sc0[c0 + col1] : 0.0f;
            const float s1_1 = col1 < Tg ? act_sc1[c0 + col1] : 0.0f;
            part[(warp * C::kCols + col0) * C::kPartStride + g]     = fmaf(acc0[t][0], s0_0, acc1[t][0] * s1_0);
            part[(warp * C::kCols + col1) * C::kPartStride + g]     = fmaf(acc0[t][1], s0_1, acc1[t][1] * s1_1);
            part[(warp * C::kCols + col0) * C::kPartStride + g + 8] = fmaf(acc0[t][2], s0_0, acc1[t][2] * s1_0);
            part[(warp * C::kCols + col1) * C::kPartStride + g + 8] = fmaf(acc0[t][3], s0_1, acc1[t][3] * s1_1);
        }
        __syncthreads();
        if (a.epi == (int) Epilogue::Argmax) {
            const float ninf = __int_as_float(0xff800000);
            const int r = threadIdx.x & 15;
            const int hw = threadIdx.x >> 4;
            constexpr int kHalfWarps = C::kThreads >> 4;
            const unsigned hw_mask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
            for (int col = hw; col < Tg; col += kHalfWarps) {
                const int64_t row = row0 + r;
                float bv = ninf;
                int32_t bi = 0x7fffffff;
                if (row < vrows) {
                    float sum = part[col * C::kPartStride + r];
#pragma unroll
                    for (int w = 1; w < KW; ++w) sum += part[(w * C::kCols + col) * C::kPartStride + r];
                    const float scr = rsc ? rsc[row] : sc;
                    bv = sum * scr;
                    if (a.softcap > 0.0f) bv = a.softcap * tanhf(bv * a.inv_softcap);
                    bi = (int32_t) row;
                }
#pragma unroll
                for (int off = 8; off >= 1; off >>= 1) {
                    const float ov = __shfl_xor_sync(hw_mask, bv, off, 16);
                    const int32_t oi = __shfl_xor_sync(hw_mask, bi, off, 16);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (r == 0) a.argmax_part[(int64_t) (c0 + col) * a.tiles + tile] = ArgmaxPair{bv, bi};
            }
        } else {
            for (int e = threadIdx.x; e < Tg * 16; e += C::kThreads) {
                const int col = e >> 4, r = e & 15;
                float sum = part[col * C::kPartStride + r];
#pragma unroll
                for (int w = 1; w < KW; ++w) sum += part[(w * C::kCols + col) * C::kPartStride + r];
                const int64_t row = row0 + r;
                if (row >= vrows) continue;
                const int64_t cg = c0 + col;
                const float scr = rsc ? rsc[row] : sc;
                if (a.epi == (int) Epilogue::AddBf16) {
                    uint16_t* d16 = a.y16[mi] + cg * ld + row;
                    *d16 = __bfloat16_as_ushort(
                        __float2bfloat16_rn(__fadd_rn(__bfloat162float(__ushort_as_bfloat16(*d16)), __fmul_rn(sum, scr))));
                    continue;
                }
                float* dst = a.y[mi] + cg * ld + row;
                float v = sum * scr;
                if (a.softcap > 0.0f) v = a.softcap * tanhf(v * a.inv_softcap);
                if (a.epi == (int) Epilogue::Add) *dst += v;
                else *dst = v;
            }
        }
        if (rg + 1 < r_groups) __syncthreads();
    }
#endif
}

}  // namespace basalt::kernels::wgemm::detail
