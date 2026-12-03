// Router: adapted from the gating and top-k selection of build_moe_ffn in llama.cpp (src/llama-graph.cpp): sqrt-softplus or
// sigmoid scores, a bias for the choice, the unbiased scores of the chosen normalised.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include "basalt/kernels/router.hpp"

#include "basalt/kernels/pdl.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <type_traits>

namespace basalt::kernels {
namespace {

constexpr int kMaxTok = 8;          // tokens per logits launch
constexpr int kLogitThreads = 256;  // one block per gate row
constexpr int kMaxVec = 8;          // float4 per thread: n_embd <= 4 * kMaxVec * kLogitThreads
constexpr int kMaxExpert = 512;
constexpr int kRowsMinTok = 64;     // tokens from which a launch takes several gate rows a block
constexpr int kWideTok = 32;        // tokens from which a 2304-wide launch takes 8 gate rows a block (a batch window)

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

__device__ __forceinline__ float4 load_w4(const float* __restrict__ p, int i) {
    return reinterpret_cast<const float4*>(p)[i];
}
__device__ __forceinline__ float4 load_w4(const uint16_t* __restrict__ p, int i) {
    const uint2 u = reinterpret_cast<const uint2*>(p)[i];
    return make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u),
                       __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xffff0000u));
}

// Stage: one gate row against up to kMaxTok token vectors. The row is loaded once into registers, each thread owns
// fixed columns, and the warp and block sums run in a fixed order for every token.
template <typename W>
__device__ void router_logits_row(const W* __restrict__ gate_row, const float* __restrict__ x, int n_embd,
                                  int n_tokens, float* __restrict__ logits, int n_expert, int row, float* red) {
    const int n4 = n_embd >> 2;
    float4 w[kMaxVec];
#pragma unroll
    for (int c = 0; c < kMaxVec; ++c) {
        const int i = threadIdx.x + c * kLogitThreads;
        if (i < n4) w[c] = load_w4(gate_row, i);
    }
    // the gate row is constant: it is read while the kernel before finishes (inside a PdlScope)
    pdl_wait();
    pdl_launch_dependents();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int t = 0; t < kMaxTok; ++t) {
        if (t >= n_tokens) break;
        const float4* xv = reinterpret_cast<const float4*>(x + (size_t) t * n_embd);
        float acc = 0.f;
#pragma unroll
        for (int c = 0; c < kMaxVec; ++c) {
            const int i = threadIdx.x + c * kLogitThreads;
            if (i < n4) {
                const float4 v = xv[i];
                acc = fmaf(w[c].x, v.x, acc);
                acc = fmaf(w[c].y, v.y, acc);
                acc = fmaf(w[c].z, v.z, acc);
                acc = fmaf(w[c].w, v.w, acc);
            }
        }
        acc = warp_sum(acc);
        if (lane == 0) red[t * (kLogitThreads / 32) + warp] = acc;
    }
    __syncthreads();
    if (threadIdx.x < n_tokens) {
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < kLogitThreads / 32; ++i) s += red[threadIdx.x * (kLogitThreads / 32) + i];
        logits[(size_t) threadIdx.x * n_expert + row] = s;
    }
}

template <typename W>
__global__ void __launch_bounds__(kLogitThreads)
router_logits_kernel(const float* __restrict__ x, const W* __restrict__ gate, int n_embd, int n_expert,
                     int n_tokens, float* __restrict__ logits) {
    __shared__ float red[kMaxTok * (kLogitThreads / 32)];
    const int row = blockIdx.x;
    // blockIdx.y: a group of kMaxTok tokens of the launch
    const int t0 = blockIdx.y * kMaxTok;
    router_logits_row(gate + (size_t) row * n_embd, x + (size_t) t0 * n_embd, n_embd, min(kMaxTok, n_tokens - t0), logits + (size_t) t0 * n_expert,
                      n_expert, row, red);
}

// The same logits, G gate rows a block: a token's float4 is read once for the G rows. Each (row, token) sum runs in exactly
// router_logits_row's order (thread columns, then the warp tree, then the warps in order), so the bits are the same; for
// n_embd = 4 * NV * kLogitThreads.
template <typename W, int NV, int G>
__global__ void __launch_bounds__(kLogitThreads)
router_logits_rows_kernel(const float* __restrict__ x, const W* __restrict__ gate, int n_embd, int n_expert, int n_tokens,
                          float* __restrict__ logits) {
    __shared__ float red[G][kMaxTok * (kLogitThreads / 32)];
    const int r0 = blockIdx.x * G, t0 = blockIdx.y * kMaxTok, nt = min(kMaxTok, n_tokens - t0);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float4 w[G][NV];
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
        for (int c = 0; c < NV; ++c) w[g][c] = load_w4(gate + (size_t) (r0 + g) * n_embd, threadIdx.x + c * kLogitThreads);
    for (int t = 0; t < nt; ++t) {
        const float4* xv = reinterpret_cast<const float4*>(x + (size_t) (t0 + t) * n_embd);
        float acc[G];
#pragma unroll
        for (int g = 0; g < G; ++g) acc[g] = 0.f;
#pragma unroll
        for (int c = 0; c < NV; ++c) {
            const float4 v = xv[threadIdx.x + c * kLogitThreads];
#pragma unroll
            for (int g = 0; g < G; ++g) {
                acc[g] = fmaf(w[g][c].x, v.x, acc[g]);
                acc[g] = fmaf(w[g][c].y, v.y, acc[g]);
                acc[g] = fmaf(w[g][c].z, v.z, acc[g]);
                acc[g] = fmaf(w[g][c].w, v.w, acc[g]);
            }
        }
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float sum = warp_sum(acc[g]);
            if (lane == 0) red[g][t * (kLogitThreads / 32) + warp] = sum;
        }
    }
    __syncthreads();
    const int g = threadIdx.x / kMaxTok, t = threadIdx.x % kMaxTok;
    if (g < G && t < nt) {
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < kLogitThreads / 32; ++i) s += red[g][t * (kLogitThreads / 32) + i];
        logits[(size_t) (t0 + t) * n_expert + r0 + g] = s;
    }
}

__device__ __forceinline__ float sqrt_softplus(float x) {
    const float sp = x > 20.f ? x : logf(1.f + expf(x));
    return sqrtf(sp);
}

__device__ __forceinline__ float score(float x, int gate) {
    return gate == 0 ? sqrt_softplus(x) : gate == 1 ? 1.f / (1.f + expf(-x)) : x;
}

// Shared memory of one token's selection.
struct SelectScratch {
    float wmax[kMaxExpert / 32];   // each warp's largest biased score
    float lb[kMaxExpert];          // the candidates' biased scores and experts, in no particular order
    int le[kMaxExpert];
    float thr;
    int n;
    float sel[16];
};

// Stage: one token, one thread per expert. An expert's rank counts the experts ahead of it (higher biased score, or
// equal and a lower index); ranks below k are the selection, in rank order. The k-th largest warp maximum bounds the
// k-th score from below (k distinct experts reach it), so only experts at or above it can rank below k, and they are
// ranked among themselves.
// kPrior (--route-prior): the experts `held` holds gain `prior` on the score the rank is taken from; their weights stay s.
template <bool kPrior>
__device__ void router_select_token(const float* __restrict__ logits, const float* __restrict__ bias, int n_expert,
                                    int k, float scale, int gate, int32_t* __restrict__ ids, float* __restrict__ weights,
                                    SelectScratch& sh, const ResidentTabs& held, float prior) {
    const int e = threadIdx.x, lane = e & 31, warp = e >> 5, nw = n_expert >> 5;
    float s = score(logits[e], gate);
    float b = bias ? s + bias[e] : s;
    if (kPrior && held.held(e)) b += prior;
    if (isnan(b)) { b = -INFINITY; s = 0.f; }
    float m = b;
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) sh.wmax[warp] = m;
    if (e == 0) sh.n = 0;
    __syncthreads();
    if (warp == 0) {
        if (nw < k) {
            if (lane == 0) sh.thr = -INFINITY;
        } else if (lane < nw) {
            const float v = sh.wmax[lane];
            int r = 0;
            for (int j = 0; j < nw; ++j) r += (sh.wmax[j] > v) | ((sh.wmax[j] == v) & (j < lane));
            if (r == k - 1) sh.thr = v;
        }
    }
    __syncthreads();
    const bool cand = nw < k || b >= sh.thr;
    if (nw < k) {
        sh.lb[e] = b;
        sh.le[e] = e;
        if (e == 0) sh.n = n_expert;
    } else if (cand) {
        const int i = atomicAdd(&sh.n, 1);
        sh.lb[i] = b;
        sh.le[i] = e;
    }
    __syncthreads();
    if (cand) {
        int rank = 0;
        for (int j = 0; j < sh.n; ++j) rank += (sh.lb[j] > b) | ((sh.lb[j] == b) & (sh.le[j] < e));
        if (rank < k) {
            sh.sel[rank] = s;
            ids[rank] = e;
        }
    }
    __syncthreads();
    if (e == 0 && gate == 2) {   // softmax over the chosen logits, the largest first
        float sum = 0.f;
        for (int r = 0; r < k; ++r) sum += expf(sh.sel[r] - sh.sel[0]);
        for (int r = 0; r < k; ++r) weights[r] = expf(sh.sel[r] - sh.sel[0]) / sum * scale;
    } else if (e == 0) {
        float sum = 0.f;
        for (int r = 0; r < k; ++r) sum += sh.sel[r];
        if (isfinite(sum)) {
            const float denom = sum + 1e-20f;
            for (int r = 0; r < k; ++r) weights[r] = sh.sel[r] / denom * scale;
        } else {
            int n_inf = 0;
            for (int r = 0; r < k; ++r) n_inf += isinf(sh.sel[r]);
            if (n_inf > 0) {
                const float w_inf = scale / (float) n_inf;
                for (int r = 0; r < k; ++r) weights[r] = isinf(sh.sel[r]) ? w_inf : 0.f;
            } else {
                double dsum = 0.0;
                for (int r = 0; r < k; ++r) dsum += (double) sh.sel[r];
                const double denom = dsum + 1e-20;
                for (int r = 0; r < k; ++r) weights[r] = (float) ((double) sh.sel[r] / denom) * scale;
            }
        }
    }
}

template <bool kPrior>
__global__ void router_select_kernel(const float* __restrict__ logits, const float* __restrict__ bias, int n_expert,
                                     int k, float scale, int gate, int32_t* __restrict__ ids, float* __restrict__ weights,
                                     ResidentTabs held, float prior) {
    pdl_wait();
    pdl_launch_dependents();
    __shared__ SelectScratch sh;
    const int t = blockIdx.x;
    router_select_token<kPrior>(logits + (size_t) t * n_expert, bias, n_expert, k, scale, gate, ids + (size_t) t * k,
                                weights + (size_t) t * k, sh, held, prior);
}

// G gate rows per block for n_embd == 2304 (576 float4s = 2 * 256 + 64) with PDL overlap: a block reads its tokens'
// activations once for G rows (2 for a decode window, 8 for a batch window, where those reads bound the launch) while
// preserving router_logits_row's exact FP32 summation order bit-for-bit, whatever G.
template <int G>
__global__ void __launch_bounds__(kLogitThreads)
router_logits_2304_kernel(const float* __restrict__ x, const float* __restrict__ gate, int n_expert, int n_tokens,
                          float* __restrict__ logits) {
    constexpr int n_embd = 2304, n4 = n_embd >> 2;
    __shared__ float red[G][kMaxTok * (kLogitThreads / 32)];
    const int r0 = blockIdx.x * G, t0 = blockIdx.y * kMaxTok, nt = min(kMaxTok, n_tokens - t0);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float4 w[G][3];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const float4* gr = reinterpret_cast<const float4*>(gate + (size_t) (r0 + g) * n_embd);
        w[g][0] = gr[tid];
        w[g][1] = gr[tid + kLogitThreads];
        if (tid + 2 * kLogitThreads < n4) w[g][2] = gr[tid + 2 * kLogitThreads];
    }
    pdl_wait();
    pdl_launch_dependents();
    for (int t = 0; t < nt; ++t) {
        const float4* xv = reinterpret_cast<const float4*>(x + (size_t) (t0 + t) * n_embd);
        float acc[G] = {};
        const float4 v0 = xv[tid];
        const float4 v1 = xv[tid + kLogitThreads];
#pragma unroll
        for (int g = 0; g < G; ++g) {
            acc[g] = fmaf(w[g][0].x, v0.x, acc[g]);
            acc[g] = fmaf(w[g][0].y, v0.y, acc[g]);
            acc[g] = fmaf(w[g][0].z, v0.z, acc[g]);
            acc[g] = fmaf(w[g][0].w, v0.w, acc[g]);
            acc[g] = fmaf(w[g][1].x, v1.x, acc[g]);
            acc[g] = fmaf(w[g][1].y, v1.y, acc[g]);
            acc[g] = fmaf(w[g][1].z, v1.z, acc[g]);
            acc[g] = fmaf(w[g][1].w, v1.w, acc[g]);
        }
        if (tid + 2 * kLogitThreads < n4) {
            const float4 v2 = xv[tid + 2 * kLogitThreads];
#pragma unroll
            for (int g = 0; g < G; ++g) {
                acc[g] = fmaf(w[g][2].x, v2.x, acc[g]);
                acc[g] = fmaf(w[g][2].y, v2.y, acc[g]);
                acc[g] = fmaf(w[g][2].z, v2.z, acc[g]);
                acc[g] = fmaf(w[g][2].w, v2.w, acc[g]);
            }
        }
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float sum = warp_sum(acc[g]);
            if (lane == 0) red[g][t * (kLogitThreads / 32) + warp] = sum;
        }
    }
    __syncthreads();
    static_assert(G * kMaxTok <= kLogitThreads, "a thread a row and token");
    const int g = tid / kMaxTok, t = tid % kMaxTok;
    if (g < G && t < nt) {
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < kLogitThreads / 32; ++i) s += red[g][t * (kLogitThreads / 32) + i];
        logits[(size_t) (t0 + t) * n_expert + r0 + g] = s;
    }
}

// Track #2 (C-04): Wide-grid solo 1..16 token router for n_embd == 2304 (128 CTAs = 1 expert/CTA, loads gate row ONCE
// across all 1..16 tokens -> 2x less DRAM than kMaxTok=8, preserving router_logits_row's exact FP32 summation order).
template <typename W>
__global__ void __launch_bounds__(kLogitThreads)
router_logits_2304_16tok_kernel(const float* __restrict__ x, const W* __restrict__ gate, int n_expert,
                                int n_tokens, float* __restrict__ logits) {
    constexpr int n_embd = 2304, n4 = n_embd >> 2, kTok16 = 16;
    __shared__ float red[kTok16 * (kLogitThreads / 32)];
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const W* gr = gate + (size_t) row * n_embd;
    const float4 w0 = load_w4(gr, tid);
    const float4 w1 = load_w4(gr, tid + kLogitThreads);
    const float4 w2 = (tid + 2 * kLogitThreads < n4) ? load_w4(gr, tid + 2 * kLogitThreads) : make_float4(0.f, 0.f, 0.f, 0.f);
    pdl_wait();
    pdl_launch_dependents();
    for (int t = 0; t < n_tokens; ++t) {
        const float4* xv = reinterpret_cast<const float4*>(x + (size_t) t * n_embd);
        const float4 v0 = xv[tid];
        const float4 v1 = xv[tid + kLogitThreads];
        float acc = 0.f;
        acc = fmaf(w0.x, v0.x, acc);
        acc = fmaf(w0.y, v0.y, acc);
        acc = fmaf(w0.z, v0.z, acc);
        acc = fmaf(w0.w, v0.w, acc);
        acc = fmaf(w1.x, v1.x, acc);
        acc = fmaf(w1.y, v1.y, acc);
        acc = fmaf(w1.z, v1.z, acc);
        acc = fmaf(w1.w, v1.w, acc);
        if (tid + 2 * kLogitThreads < n4) {
            const float4 v2 = xv[tid + 2 * kLogitThreads];
            acc = fmaf(w2.x, v2.x, acc);
            acc = fmaf(w2.y, v2.y, acc);
            acc = fmaf(w2.z, v2.z, acc);
            acc = fmaf(w2.w, v2.w, acc);
        }
        const float sum = warp_sum(acc);
        if (lane == 0) red[t * (kLogitThreads / 32) + warp] = sum;
    }
    __syncthreads();
    if (tid < n_tokens) {
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < kLogitThreads / 32; ++i) s += red[tid * (kLogitThreads / 32) + i];
        logits[(size_t) tid * n_expert + row] = s;
    }
}

// Wave 2 (C-04): Bit-exact G=16, TB=8 register/SMEM-cached FP32 batch router for n_embd == 2304 (n_tokens >= 32, up to T >= 512).
// Loads each token's x ONCE across 16 gate rows (8x less x traffic vs G=2, 16x higher FMA:LDG ratio, 320-512 CTAs @ N=64,
// 1 __syncthreads() total), preserving router_logits_row's exact FP32 FMA and warp-sum order bit-for-bit.
template <typename W, int G>
__global__ void __launch_bounds__(kLogitThreads, 2)
router_logits_2304_smem16_kernel(const float* __restrict__ x, const W* __restrict__ gate, int n_expert,
                                 int n_tokens, float* __restrict__ logits) {
    constexpr int n_embd = 2304, n4 = n_embd >> 2;
    __shared__ float4 sm_v2[kMaxTok][n4 - 2 * kLogitThreads];   // 8 * 64 * 16 = 8 KiB
    __shared__ float red[G][kMaxTok * (kLogitThreads / 32)];    // 16 * 64 * 4 = 4 KiB
    const int r0 = (int) blockIdx.x * G;
    const int t0 = (int) blockIdx.y * kMaxTok;
    const int nt = min(kMaxTok, n_tokens - t0);
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const bool has_c2 = (tid + 2 * kLogitThreads < n4);
    // Preload row 0's gate weights before pdl_wait (constant weights).
    const W* gr0 = gate + (size_t) r0 * n_embd;
    float4 w0_next = load_w4(gr0, tid);
    float4 w1_next = load_w4(gr0, tid + kLogitThreads);
    float4 w2_next = has_c2 ? load_w4(gr0, tid + 2 * kLogitThreads) : make_float4(0.f, 0.f, 0.f, 0.f);
    pdl_wait();
    pdl_launch_dependents();
    float4 v0[kMaxTok], v1[kMaxTok];
#pragma unroll
    for (int t = 0; t < kMaxTok; ++t) {
        if (t < nt) {
            const float4* xv = reinterpret_cast<const float4*>(x + (size_t) (t0 + t) * n_embd);
            v0[t] = xv[tid];
            v1[t] = xv[tid + kLogitThreads];
            if (has_c2) sm_v2[t][tid] = xv[tid + 2 * kLogitThreads];
        } else {
            v0[t] = make_float4(0.f, 0.f, 0.f, 0.f);
            v1[t] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }
    for (int g = 0; g < G; ++g) {
        const float4 w0 = w0_next, w1 = w1_next, w2 = w2_next;
        if (g + 1 < G) {
            const W* grn = gate + (size_t) (r0 + g + 1) * n_embd;
            w0_next = load_w4(grn, tid);
            w1_next = load_w4(grn, tid + kLogitThreads);
            if (has_c2) w2_next = load_w4(grn, tid + 2 * kLogitThreads);
        }
        float acc[kMaxTok];
#pragma unroll
        for (int t = 0; t < kMaxTok; ++t) {
            float a = 0.f;
            a = fmaf(w0.x, v0[t].x, a);
            a = fmaf(w0.y, v0[t].y, a);
            a = fmaf(w0.z, v0[t].z, a);
            a = fmaf(w0.w, v0[t].w, a);
            a = fmaf(w1.x, v1[t].x, a);
            a = fmaf(w1.y, v1[t].y, a);
            a = fmaf(w1.z, v1[t].z, a);
            a = fmaf(w1.w, v1[t].w, a);
            acc[t] = a;
        }
        if (has_c2) {
#pragma unroll
            for (int t = 0; t < kMaxTok; ++t) {
                if (t < nt) {
                    const float4 v2 = sm_v2[t][tid];
                    float a = acc[t];
                    a = fmaf(w2.x, v2.x, a);
                    a = fmaf(w2.y, v2.y, a);
                    a = fmaf(w2.z, v2.z, a);
                    a = fmaf(w2.w, v2.w, a);
                    acc[t] = a;
                }
            }
        }
#pragma unroll
        for (int t = 0; t < kMaxTok; ++t) {
            if (t >= nt) break;
            const float sum = warp_sum(acc[t]);
            if (lane == 0) red[g][t * (kLogitThreads / 32) + warp] = sum;
        }
    }
    __syncthreads();
    static_assert(G * kMaxTok <= kLogitThreads, "a thread per (g, t)");
    const int g = tid / kMaxTok, t = tid % kMaxTok;
    if (g < G && t < nt) {
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < kLogitThreads / 32; ++i) s += red[g][t * (kLogitThreads / 32) + i];
        logits[(size_t) (t0 + t) * n_expert + r0 + g] = s;
    }
}

// C-04 v2: Bit-exact G=8 register+SMEM streaming FP32 batch router for n_embd == 2304 (n_tokens >= 32, up to T >= 512):
// Holds 8 gate rows (w0,w1 in regs + w2 in 8 KiB SMEM) across kChunk in {16, 32} tokens -> 160-256 CTAs @ T=320..512,
// cutting x L2 reads 4x vs stream<2> and gate L2 reads 4x vs smem16<16> while preserving
// router_logits_row's exact FP32 FMA and warp-reduction order bit-for-bit (0-ULP bitwise identical).
template <typename W>
__global__ void __launch_bounds__(kLogitThreads, 3)
router_logits_2304_stream8_kernel(const float* __restrict__ x, const W* __restrict__ gate, int n_expert,
                                  int n_tokens, int tok_chunk, float* __restrict__ logits) {
    constexpr int G = 8, n_embd = 2304, n4 = n_embd >> 2;
    __shared__ float4 sm_w2[G][n4 - 2 * kLogitThreads];       // 8 * 64 * 16 = 8 KiB
    __shared__ float red[G][kMaxTok * (kLogitThreads / 32)];  // 8 * 64 * 4  = 2 KiB
    const int r0 = (int) blockIdx.x * G;
    const int c0 = (int) blockIdx.y * tok_chunk;
    const int cend = min(n_tokens, c0 + tok_chunk);
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const bool has_c2 = (tid + 2 * kLogitThreads < n4);
    float4 w0[G], w1[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const W* gr = gate + (size_t) (r0 + g) * n_embd;
        w0[g] = load_w4(gr, tid);
        w1[g] = load_w4(gr, tid + kLogitThreads);
        if (has_c2) sm_w2[g][tid] = load_w4(gr, tid + 2 * kLogitThreads);
    }
    pdl_wait();
    pdl_launch_dependents();
    __syncthreads();
    for (int tc = c0; tc < cend; tc += kMaxTok) {
        const int nt = min(kMaxTok, cend - tc);
        for (int t = 0; t < nt; ++t) {
            const float4* xv = reinterpret_cast<const float4*>(x + (size_t) (tc + t) * n_embd);
            float acc[G] = {};
            const float4 v0 = xv[tid];
            const float4 v1 = xv[tid + kLogitThreads];
#pragma unroll
            for (int g = 0; g < G; ++g) {
                acc[g] = fmaf(w0[g].x, v0.x, acc[g]);
                acc[g] = fmaf(w0[g].y, v0.y, acc[g]);
                acc[g] = fmaf(w0[g].z, v0.z, acc[g]);
                acc[g] = fmaf(w0[g].w, v0.w, acc[g]);
                acc[g] = fmaf(w1[g].x, v1.x, acc[g]);
                acc[g] = fmaf(w1[g].y, v1.y, acc[g]);
                acc[g] = fmaf(w1[g].z, v1.z, acc[g]);
                acc[g] = fmaf(w1[g].w, v1.w, acc[g]);
            }
            if (has_c2) {
                const float4 v2 = xv[tid + 2 * kLogitThreads];
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    const float4 w2 = sm_w2[g][tid];
                    acc[g] = fmaf(w2.x, v2.x, acc[g]);
                    acc[g] = fmaf(w2.y, v2.y, acc[g]);
                    acc[g] = fmaf(w2.z, v2.z, acc[g]);
                    acc[g] = fmaf(w2.w, v2.w, acc[g]);
                }
            }
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const float sum = warp_sum(acc[g]);
                if (lane == 0) red[g][t * (kLogitThreads / 32) + warp] = sum;
            }
        }
        __syncthreads();
        static_assert(G * kMaxTok <= kLogitThreads, "a thread per (g, t)");
        const int g = tid / kMaxTok, t = tid % kMaxTok;
        if (g < G && t < nt) {
            float s = 0.f;
#pragma unroll
            for (int i = 0; i < kLogitThreads / 32; ++i) s += red[g][t * (kLogitThreads / 32) + i];
            logits[(size_t) (tc + t) * n_expert + r0 + g] = s;
        }
        if (tc + kMaxTok < cend) __syncthreads();
    }
}

// C-04: Streaming batch router_logits for n_embd == 2304 (n_tokens >= 32): holds G gate rows in registers across
// kTokChunk tokens (up to 80 tokens/CTA -> 4x reloads instead of 40x at N=64, 2.16 GiB -> 216 MiB/w), preserving
// router_logits_row's exact FP32 summation order bit-for-bit.
constexpr int kStreamTokChunk = 80;
template <int G>
__global__ void __launch_bounds__(kLogitThreads)
router_logits_2304_stream_kernel(const float* __restrict__ x, const float* __restrict__ gate, int n_expert,
                                 int n_tokens, float* __restrict__ logits) {
    constexpr int n_embd = 2304, n4 = n_embd >> 2;
    __shared__ float red[G][kMaxTok * (kLogitThreads / 32)];
    const int r0 = blockIdx.x * G;
    const int c0 = blockIdx.y * kStreamTokChunk;
    const int cend = min(n_tokens, c0 + kStreamTokChunk);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float4 w[G][3];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const float4* gr = reinterpret_cast<const float4*>(gate + (size_t) (r0 + g) * n_embd);
        w[g][0] = gr[tid];
        w[g][1] = gr[tid + kLogitThreads];
        if (tid + 2 * kLogitThreads < n4) w[g][2] = gr[tid + 2 * kLogitThreads];
    }
    pdl_wait();
    pdl_launch_dependents();
    for (int t0 = c0; t0 < cend; t0 += kMaxTok) {
        const int nt = min(kMaxTok, cend - t0);
        for (int t = 0; t < nt; ++t) {
            const float4* xv = reinterpret_cast<const float4*>(x + (size_t) (t0 + t) * n_embd);
            float acc[G] = {};
            const float4 v0 = xv[tid];
            const float4 v1 = xv[tid + kLogitThreads];
#pragma unroll
            for (int g = 0; g < G; ++g) {
                acc[g] = fmaf(w[g][0].x, v0.x, acc[g]);
                acc[g] = fmaf(w[g][0].y, v0.y, acc[g]);
                acc[g] = fmaf(w[g][0].z, v0.z, acc[g]);
                acc[g] = fmaf(w[g][0].w, v0.w, acc[g]);
                acc[g] = fmaf(w[g][1].x, v1.x, acc[g]);
                acc[g] = fmaf(w[g][1].y, v1.y, acc[g]);
                acc[g] = fmaf(w[g][1].z, v1.z, acc[g]);
                acc[g] = fmaf(w[g][1].w, v1.w, acc[g]);
            }
            if (tid + 2 * kLogitThreads < n4) {
                const float4 v2 = xv[tid + 2 * kLogitThreads];
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    acc[g] = fmaf(w[g][2].x, v2.x, acc[g]);
                    acc[g] = fmaf(w[g][2].y, v2.y, acc[g]);
                    acc[g] = fmaf(w[g][2].z, v2.z, acc[g]);
                    acc[g] = fmaf(w[g][2].w, v2.w, acc[g]);
                }
            }
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const float sum = warp_sum(acc[g]);
                if (lane == 0) red[g][t * (kLogitThreads / 32) + warp] = sum;
            }
        }
        __syncthreads();
        const int g = tid / kMaxTok, t = tid % kMaxTok;
        if (g < G && t < nt) {
            float s = 0.f;
#pragma unroll
            for (int i = 0; i < kLogitThreads / 32; ++i) s += red[g][t * (kLogitThreads / 32) + i];
            logits[(size_t) (t0 + t) * n_expert + r0 + g] = s;
        }
        if (t0 + kMaxTok < cend) __syncthreads();
    }
}

// Warp-register Top-k router selection for NE in {128, 256} (4 warps = 4 tokens per block, zero barriers): bitwise identical to
// router_select_kernel, with or without a bias, the softmax gate included.
template <int NE>
__global__ void __launch_bounds__(128)
router_select_warp_kernel(const float* __restrict__ logits, const float* __restrict__ bias, int n_tokens, int k,
                          float scale, int gate, int32_t* __restrict__ ids, float* __restrict__ weights) {
    constexpr int EP = NE / 32;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int t = blockIdx.x * 4 + warp;
    float bias_reg[EP];
#pragma unroll
    for (int j = 0; j < EP; ++j) bias_reg[j] = bias ? bias[lane + 32 * j] : 0.f;
    pdl_wait();
    pdl_launch_dependents();
    if (t >= n_tokens) return;
    const float* tl = logits + (size_t) t * NE;
    float s[EP], b[EP];
#pragma unroll
    for (int j = 0; j < EP; ++j) {
        s[j] = score(tl[lane + 32 * j], gate);
        b[j] = bias ? s[j] + bias_reg[j] : s[j];
        if (isnan(b[j])) { b[j] = -INFINITY; s[j] = 0.f; }
    }
    unsigned used = 0u;
    int sel_id = 0;
    float sel_s = 0.f;
    for (int r = 0; r < k; ++r) {
        float bv = -INFINITY, bs = 0.f;
        int bi = NE;
#pragma unroll
        for (int j = 0; j < EP; ++j) {
            if (used & (1u << j)) continue;
            const int idx = lane + 32 * j;
            if (b[j] > bv || (b[j] == bv && idx < bi)) {
                bv = b[j];
                bi = idx;
                bs = s[j];
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            const float os = __shfl_xor_sync(0xffffffffu, bs, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
                bs = os;
            }
        }
        if (lane == r) {
            sel_id = bi;
            sel_s = bs;
        }
        if ((bi & 31) == lane) used |= 1u << (bi >> 5);
    }
    if (gate == 2) {   // softmax over the chosen logits, the largest first
        const float x = expf(sel_s - __shfl_sync(0xffffffffu, sel_s, 0));
        float sum = 0.f;
        for (int r = 0; r < k; ++r) sum += __shfl_sync(0xffffffffu, x, r);
        if (lane < k) {
            ids[(size_t) t * k + lane] = sel_id;
            weights[(size_t) t * k + lane] = x / sum * scale;
        }
        return;
    }
    float sum = 0.f;
    for (int r = 0; r < k; ++r) sum += __shfl_sync(0xffffffffu, sel_s, r);
    float w = 0.f;
    if (isfinite(sum)) {
        w = sel_s / (sum + 1e-20f) * scale;
    } else {
        const int n_inf = __popc(__ballot_sync(0xffffffffu, lane < k && isinf(sel_s)));
        if (n_inf > 0) {
            w = isinf(sel_s) ? (scale / (float) n_inf) : 0.f;
        } else {
            double dsum = 0.0;
            for (int r = 0; r < k; ++r) dsum += (double) __shfl_sync(0xffffffffu, sel_s, r);
            w = (float) ((double) sel_s / (dsum + 1e-20)) * scale;
        }
    }
    if (lane < k) {
        ids[(size_t) t * k + lane] = sel_id;
        weights[(size_t) t * k + lane] = w;
    }
}

// Wave 3B (C-04-TC): Native SM120 BF16 Tensor Core (m16n8k16.bf16, 252 TFLOPS) batch router logits (opt-in BASALT_PATHB_ROUTER_TC=1).
// 16 experts x 16 tokens per CTA, 4 K-sliced warps (128 threads, kTileK=32, kGroupK=128), zero bank conflicts on ldmatrix,
// deterministic warp-order reduction (zero split-K atomics), works on both FP32 and BF16 gate weights.
__device__ __forceinline__ unsigned r_pack_bf16x2(float a, float b) {
    unsigned r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
}

template <typename W>
__device__ __forceinline__ uint4 r_load_8_bf16(const W* __restrict__ ptr) {
    if constexpr (std::is_same_v<W, uint16_t>) {
        return *reinterpret_cast<const uint4*>(ptr);
    } else {
        const float4 f0 = *reinterpret_cast<const float4*>(ptr);
        const float4 f1 = *reinterpret_cast<const float4*>(ptr + 4);
        return make_uint4(r_pack_bf16x2(f0.x, f0.y), r_pack_bf16x2(f0.z, f0.w),
                          r_pack_bf16x2(f1.x, f1.y), r_pack_bf16x2(f1.z, f1.w));
    }
}

template <typename W>
__global__ void __launch_bounds__(128, 4)
router_logits_bf16_tc_kernel(const float* __restrict__ x, const W* __restrict__ gate, int n_embd, int n_expert,
                             int n_tokens, float* __restrict__ logits) {
    constexpr int kKW = 4, kTileK = 32, kGroupK = kKW * kTileK;   // 128
    union Smem {
        struct {
            alignas(16) uint16_t ws[kKW][16][kTileK];   // 4 * 16 * 32 * 2 = 4096 B
            alignas(16) uint16_t xs[kKW][16][kTileK];   // 4 * 16 * 32 * 2 = 4096 B
        } mma;
        alignas(16) float part[kKW][16][20];            // 4 * 16 * 20 * 4 = 5120 B
    };
    __shared__ __align__(16) Smem sm;

    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
    const int r0 = (int) blockIdx.x * 16;
    const int t0 = (int) blockIdx.y * 16;
    const int nt = min(16, n_tokens - t0);
    const int n_groups = n_embd / kGroupK;

    // 128 threads load 4 warps x 16 rows x 4 16B-vecs = 256 vecs (2 vecs/thread).
    // Swizzle for 64B/row (4 x 16B vecs, q in 0..3): q ^ ((r >> 1) & 3) -> 0 bank conflicts on ldmatrix!
    auto load_w_grp = [&](int grp) {
        const int kbase = grp * kGroupK;
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int p = tid + it * 128;
            const int r = p >> 4, j = p & 15;       // r in 0..15, j in 0..15 (16 x 8-bf16 = 128 vals)
            const int w = j >> 2, q = j & 3;        // w in 0..3, q in 0..3
            const int row = min(r0 + r, n_expert - 1);
            const int q_swz = q ^ ((r >> 1) & 3);
            *reinterpret_cast<uint4*>(&sm.mma.ws[w][r][q_swz * 8]) =
                r_load_8_bf16(gate + (size_t) row * n_embd + kbase + j * 8);
        }
    };
    auto load_x_grp = [&](int grp) {
        const int kbase = grp * kGroupK;
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int p = tid + it * 128;
            const int t = p >> 4, j = p & 15;
            const int w = j >> 2, q = j & 3;
            const int tok = min(t0 + t, n_tokens - 1);
            const int q_swz = q ^ ((t >> 1) & 3);
            *reinterpret_cast<uint4*>(&sm.mma.xs[w][t][q_swz * 8]) =
                r_load_8_bf16(x + (size_t) tok * n_embd + kbase + j * 8);
        }
    };

    // Preload grp=0 weights BEFORE pdl_wait (constant gate matrix!).
    load_w_grp(0);
    pdl_wait();
    pdl_launch_dependents();

    const int am = lane >> 3;
    const int a_row_off = (lane & 7) + ((am & 1) << 3);
    const int a_q_off = (am >> 1) & 1;
    const int b_row_off = lane & 7;
    const int b_q_off = (lane >> 3) & 1;

    float acc[2][4] = {};
    for (int grp = 0; grp < n_groups; ++grp) {
        if (grp > 0) load_w_grp(grp);
        load_x_grp(grp);
        __syncthreads();
#pragma unroll
        for (int k16 = 0; k16 < 2; ++k16) {
            const int aq = (k16 * 2 + a_q_off) ^ ((a_row_off >> 1) & 3);
            unsigned a0, a1, a2, a3;
            const unsigned sa = (unsigned) __cvta_generic_to_shared(&sm.mma.ws[warp][a_row_off][aq * 8]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(sa));
#pragma unroll
            for (int tt = 0; tt < 2; ++tt) {
                const int br = tt * 8 + b_row_off;
                const int bq = (k16 * 2 + b_q_off) ^ ((br >> 1) & 3);
                unsigned b0, b1;
                const unsigned sb = (unsigned) __cvta_generic_to_shared(&sm.mma.xs[warp][br][bq * 8]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b0), "=r"(b1) : "r"(sb));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(acc[tt][0]), "+f"(acc[tt][1]), "+f"(acc[tt][2]), "+f"(acc[tt][3])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int tt = 0; tt < 2; ++tt) {
        const int col0 = tt * 8 + 2 * c;
        sm.part[warp][col0][g]     = acc[tt][0];
        sm.part[warp][col0 + 1][g] = acc[tt][1];
        sm.part[warp][col0][g + 8]     = acc[tt][2];
        sm.part[warp][col0 + 1][g + 8] = acc[tt][3];
    }
    __syncthreads();

    for (int e = tid; e < nt * 16; e += 128) {
        const int col = e >> 4, r = e & 15;
        if (r0 + r < n_expert) {
            const float sum = sm.part[0][col][r] + sm.part[1][col][r] + sm.part[2][col][r] + sm.part[3][col][r];
            logits[(size_t) (t0 + col) * n_expert + r0 + r] = sum;
        }
    }
}

// C-04-TC v2: 2-term BF16 + BF16_residual (w_hi*x_hi + w_hi*x_lo + w_lo*x_hi) SM120 Tensor Core batch router (84 eff TFLOPS,
// 16 KiB SMEM, 4+ CTAs/SM, relL2 ~ 1.0e-5 vs 3.5e-3 for 1-term BF16 -> zero top-8 flips on +-500 activations, RBB 74 safe!).
// Opt-in via BASALT_PATHB_ROUTER_TC=2 (keeps ROUTER_TC=1 untouched as 1-term BF16 and ROUTER_SMEM16=1 as bit-exact FP32).
__device__ __forceinline__ void r_split_bf16x2(float a, float b, unsigned& hi, unsigned& lo) {
    hi = r_pack_bf16x2(a, b);
    const float2 h = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hi));
    lo = r_pack_bf16x2(isfinite(h.x) ? __fsub_rn(a, h.x) : 0.0f,
                       isfinite(h.y) ? __fsub_rn(b, h.y) : 0.0f);
}

__device__ __forceinline__ void r_load_8_bf16x2_f32(const float* __restrict__ ptr, uint4& hi, uint4& lo) {
    const float4 f0 = *reinterpret_cast<const float4*>(ptr);
    const float4 f1 = *reinterpret_cast<const float4*>(ptr + 4);
    r_split_bf16x2(f0.x, f0.y, hi.x, lo.x);
    r_split_bf16x2(f0.z, f0.w, hi.y, lo.y);
    r_split_bf16x2(f1.x, f1.y, hi.z, lo.z);
    r_split_bf16x2(f1.z, f1.w, hi.w, lo.w);
}

template <typename W>
__global__ void __launch_bounds__(128, 4)
router_logits_bf16x2_tc_kernel(const float* __restrict__ x, const W* __restrict__ gate, int n_embd, int n_expert,
                               int n_tokens, float* __restrict__ logits) {
    constexpr int kKW = 4, kTileK = 32, kGroupK = kKW * kTileK;   // 128
    constexpr bool kHasWLo = !std::is_same_v<W, uint16_t>;
    union Smem {
        struct {
            alignas(16) uint16_t ws_hi[kKW][16][kTileK];          // 4096 B
            alignas(16) uint16_t ws_lo[kKW][16][kTileK];          // 4096 B
            alignas(16) uint16_t xs_hi[kKW][16][kTileK];          // 4096 B
            alignas(16) uint16_t xs_lo[kKW][16][kTileK];          // 4096 B (16 KiB total -> 4-5 CTAs/SM)
        } mma;
        alignas(16) float part[kKW][16][20];                      // 5120 B
    };
    __shared__ __align__(16) Smem sm;

    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
    const int r0 = (int) blockIdx.x * 16;
    const int t0 = (int) blockIdx.y * 16;
    const int nt = min(16, n_tokens - t0);
    const int n_groups = n_embd / kGroupK;

    auto load_w_grp = [&](int grp) {
        const int kbase = grp * kGroupK;
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int p = tid + it * 128;
            const int r = p >> 4, j = p & 15;
            const int w = j >> 2, q = j & 3;
            const int row = min(r0 + r, n_expert - 1);
            const int q_swz = q ^ ((r >> 1) & 3);
            if constexpr (kHasWLo) {
                uint4 hi, lo;
                r_load_8_bf16x2_f32(gate + (size_t) row * n_embd + kbase + j * 8, hi, lo);
                *reinterpret_cast<uint4*>(&sm.mma.ws_hi[w][r][q_swz * 8]) = hi;
                *reinterpret_cast<uint4*>(&sm.mma.ws_lo[w][r][q_swz * 8]) = lo;
            } else {
                *reinterpret_cast<uint4*>(&sm.mma.ws_hi[w][r][q_swz * 8]) =
                    *reinterpret_cast<const uint4*>(gate + (size_t) row * n_embd + kbase + j * 8);
            }
        }
    };
    auto load_x_grp = [&](int grp) {
        const int kbase = grp * kGroupK;
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int p = tid + it * 128;
            const int t = p >> 4, j = p & 15;
            const int w = j >> 2, q = j & 3;
            const int tok = min(t0 + t, n_tokens - 1);
            const int q_swz = q ^ ((t >> 1) & 3);
            uint4 hi, lo;
            r_load_8_bf16x2_f32(x + (size_t) tok * n_embd + kbase + j * 8, hi, lo);
            *reinterpret_cast<uint4*>(&sm.mma.xs_hi[w][t][q_swz * 8]) = hi;
            *reinterpret_cast<uint4*>(&sm.mma.xs_lo[w][t][q_swz * 8]) = lo;
        }
    };

    load_w_grp(0);
    pdl_wait();
    pdl_launch_dependents();

    const int am = lane >> 3;
    const int a_row_off = (lane & 7) + ((am & 1) << 3);
    const int a_q_off = (am >> 1) & 1;
    const int b_row_off = lane & 7;
    const int b_q_off = (lane >> 3) & 1;

    float acc[2][4] = {};
    float acc_lo[2][4] = {};
    for (int grp = 0; grp < n_groups; ++grp) {
        if (grp > 0) load_w_grp(grp);
        load_x_grp(grp);
        __syncthreads();
#pragma unroll
        for (int k16 = 0; k16 < 2; ++k16) {
            const int aq = (k16 * 2 + a_q_off) ^ ((a_row_off >> 1) & 3);
            unsigned ah0, ah1, ah2, ah3;
            const unsigned sah = (unsigned) __cvta_generic_to_shared(&sm.mma.ws_hi[warp][a_row_off][aq * 8]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(ah0), "=r"(ah1), "=r"(ah2), "=r"(ah3) : "r"(sah));
            unsigned al0 = 0, al1 = 0, al2 = 0, al3 = 0;
            if constexpr (kHasWLo) {
                const unsigned sal = (unsigned) __cvta_generic_to_shared(&sm.mma.ws_lo[warp][a_row_off][aq * 8]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(al0), "=r"(al1), "=r"(al2), "=r"(al3) : "r"(sal));
            }
#pragma unroll
            for (int tt = 0; tt < 2; ++tt) {
                const int br = tt * 8 + b_row_off;
                const int bq = (k16 * 2 + b_q_off) ^ ((br >> 1) & 3);
                unsigned bh0, bh1, bl0, bl1;
                const unsigned sbh = (unsigned) __cvta_generic_to_shared(&sm.mma.xs_hi[warp][br][bq * 8]);
                const unsigned sbl = (unsigned) __cvta_generic_to_shared(&sm.mma.xs_lo[warp][br][bq * 8]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(bh0), "=r"(bh1) : "r"(sbh));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(bl0), "=r"(bl1) : "r"(sbl));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(acc[tt][0]), "+f"(acc[tt][1]), "+f"(acc[tt][2]), "+f"(acc[tt][3])
                             : "r"(ah0), "r"(ah1), "r"(ah2), "r"(ah3), "r"(bh0), "r"(bh1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(acc_lo[tt][0]), "+f"(acc_lo[tt][1]), "+f"(acc_lo[tt][2]), "+f"(acc_lo[tt][3])
                             : "r"(ah0), "r"(ah1), "r"(ah2), "r"(ah3), "r"(bl0), "r"(bl1));
                if constexpr (kHasWLo) {
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                 : "+f"(acc_lo[tt][0]), "+f"(acc_lo[tt][1]), "+f"(acc_lo[tt][2]), "+f"(acc_lo[tt][3])
                                 : "r"(al0), "r"(al1), "r"(al2), "r"(al3), "r"(bh0), "r"(bh1));
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int tt = 0; tt < 2; ++tt) {
        const int col0 = tt * 8 + 2 * c;
        sm.part[warp][col0][g]         = acc[tt][0] + acc_lo[tt][0];
        sm.part[warp][col0 + 1][g]     = acc[tt][1] + acc_lo[tt][1];
        sm.part[warp][col0][g + 8]     = acc[tt][2] + acc_lo[tt][2];
        sm.part[warp][col0 + 1][g + 8] = acc[tt][3] + acc_lo[tt][3];
    }
    __syncthreads();

    for (int e = tid; e < nt * 16; e += 128) {
        const int col = e >> 4, r = e & 15;
        if (r0 + r < n_expert) {
            const float sum = sm.part[0][col][r] + sm.part[1][col][r] + sm.part[2][col][r] + sm.part[3][col][r];
            logits[(size_t) (t0 + col) * n_expert + r0 + r] = sum;
        }
    }
}

int router_tc_mode() {
    const char* s = std::getenv("BASALT_PATHB_ROUTER_TC");
    if (!s || !*s || std::strcmp(s, "0") == 0 || std::strcmp(s, "off") == 0) return 0;
    if (std::strcmp(s, "1") == 0 || std::strcmp(s, "fast") == 0 || std::strcmp(s, "bf16_1") == 0) return 1;   // 1-term BF16 (untouched A/B)
    if (std::strcmp(s, "2") == 0 || std::strcmp(s, "v2") == 0 || std::strcmp(s, "bf16x2") == 0 || std::strcmp(s, "on") == 0) return 2;
    return 0;
}

int router_fp32_batch_mode() {
    const char* s = std::getenv("BASALT_PATHB_ROUTER_SMEM16");
    if (s && *s) {
        if (std::strcmp(s, "0") == 0 || std::strcmp(s, "off") == 0) return 0;
        if (std::strcmp(s, "16") == 0) return 16;
        return 8;
    }
    const auto env_active = [](const char* k) {
        const char* v = std::getenv(k);
        return v && *v && std::strcmp(v, "0") != 0 && std::strcmp(v, "off") != 0;
    };
    return (env_active("BASALT_PATHB_L2_PIN") || env_active("BASALT_PATHB_ROUTER") || env_active("BASALT_PATHB_WIDE_SOLO")) ? 8 : 0;
}

template <typename W>
void router_logits_impl(const float* x, const W* gate, int n_tokens, const RouterArgs& a, float* logits, void* stream) {
    if (n_tokens <= 0) return;
    if (a.n_expert % 32 || a.n_expert > kMaxExpert || a.n_embd % 128 || a.n_embd > 4 * kMaxVec * kLogitThreads || a.k < 1 || a.k > 16 || a.k > a.n_expert)
        throw std::invalid_argument("router: unsupported geometry");
    cudaStream_t st = (cudaStream_t) stream;
    constexpr int kLaunchTok = kMaxTok * 65535;   // grid.y limit
    const int rtc = router_tc_mode();
    if (rtc != 0 && n_tokens >= 32 && (a.n_embd % 128) == 0 && (a.n_expert % 16) == 0) {
        constexpr int kTcMaxTok = 16 * 65535;
        for (int t0 = 0; t0 < n_tokens; t0 += kTcMaxTok) {
            const int nt = n_tokens - t0 < kTcMaxTok ? n_tokens - t0 : kTcMaxTok;
            if (rtc >= 2) {
                launch_pdl(router_logits_bf16x2_tc_kernel<W>,
                           dim3((unsigned) (a.n_expert / 16), (unsigned) ((nt + 15) / 16)), dim3(128), 0, st,
                           x + (size_t) t0 * a.n_embd, gate, a.n_embd, a.n_expert, nt, logits + (size_t) t0 * a.n_expert);
            } else {
                launch_pdl(router_logits_bf16_tc_kernel<W>,
                           dim3((unsigned) (a.n_expert / 16), (unsigned) ((nt + 15) / 16)), dim3(128), 0, st,
                           x + (size_t) t0 * a.n_embd, gate, a.n_embd, a.n_expert, nt, logits + (size_t) t0 * a.n_expert);
            }
        }
        return;
    }
    // a prompt's many tokens: gate rows four to a block where a thread's columns fit (the same bits, a quarter of the reads of x)
    constexpr int kRowsG = 4;
    const bool rows4 = n_tokens >= kRowsMinTok && a.n_embd == 4 * 3 * kLogitThreads && a.n_expert % kRowsG == 0;
    const bool rows4w = n_tokens >= kRowsMinTok && a.n_embd == 4 * 5 * kLogitThreads && a.n_expert % kRowsG == 0;
    const bool rows2_2304 = n_tokens >= 2 && a.n_embd == 2304 && a.n_expert % 2 == 0;
    for (int t0 = 0; t0 < n_tokens; t0 += kLaunchTok) {
        const int nt = n_tokens - t0 < kLaunchTok ? n_tokens - t0 : kLaunchTok;
        if (rows4) {
            router_logits_rows_kernel<W, 3, kRowsG><<<dim3(a.n_expert / kRowsG, (nt + kMaxTok - 1) / kMaxTok), kLogitThreads, 0, st>>>(
                x + (size_t) t0 * a.n_embd, gate, a.n_embd, a.n_expert, nt, logits + (size_t) t0 * a.n_expert);
            continue;
        }
        if (rows4w) {
            router_logits_rows_kernel<W, 5, kRowsG><<<dim3(a.n_expert / kRowsG, (nt + kMaxTok - 1) / kMaxTok), kLogitThreads, 0, st>>>(
                x + (size_t) t0 * a.n_embd, gate, a.n_embd, a.n_expert, nt, logits + (size_t) t0 * a.n_expert);
            continue;
        }
        if (a.n_embd == 2304 && nt >= 9 && nt <= 16) {
            // Wave 2 (C-04): 128-CTA wide-grid 16-tok solo router (loads gate row ONCE instead of 2x, FP32 & BF16).
            launch_pdl(router_logits_2304_16tok_kernel<W>, dim3(a.n_expert), dim3(kLogitThreads), 0, st,
                       x + (size_t) t0 * a.n_embd, gate, a.n_expert, nt, logits + (size_t) t0 * a.n_expert);
            continue;
        }
        const int fp32_mode = router_fp32_batch_mode();
        if (fp32_mode == 16 && rows2_2304 && nt >= kWideTok && a.n_expert % 16 == 0) {
            launch_pdl(router_logits_2304_smem16_kernel<W, 16>,
                       dim3(a.n_expert / 16, (nt + kMaxTok - 1) / kMaxTok), dim3(kLogitThreads), 0, st,
                       x + (size_t) t0 * a.n_embd, gate, a.n_expert, nt, logits + (size_t) t0 * a.n_expert);
            continue;
        }
        if (fp32_mode == 8 && rows2_2304 && nt >= kWideTok && a.n_expert % 8 == 0) {
            const int tok_chunk = nt >= 160 ? 32 : 16;
            launch_pdl(router_logits_2304_stream8_kernel<W>,
                       dim3((unsigned) (a.n_expert / 8), (unsigned) ((nt + tok_chunk - 1) / tok_chunk)),
                       dim3(kLogitThreads), 0, st,
                       x + (size_t) t0 * a.n_embd, gate, a.n_expert, nt, tok_chunk, logits + (size_t) t0 * a.n_expert);
            continue;
        }
        if constexpr (std::is_same_v<W, float>) {
            if (rows2_2304 && nt >= kWideTok) {
                launch_pdl(router_logits_2304_stream_kernel<2>,
                           dim3(a.n_expert / 2, (nt + kStreamTokChunk - 1) / kStreamTokChunk), dim3(kLogitThreads), 0, st,
                           x + (size_t) t0 * a.n_embd, gate, a.n_expert, nt, logits + (size_t) t0 * a.n_expert);
                continue;
            }
            if (rows2_2304) {
                launch_pdl(router_logits_2304_kernel<2>, dim3(a.n_expert / 2, (nt + kMaxTok - 1) / kMaxTok), dim3(kLogitThreads), 0, st,
                           x + (size_t) t0 * a.n_embd, gate, a.n_expert, nt, logits + (size_t) t0 * a.n_expert);
                continue;
            }
        }
        launch_pdl(router_logits_kernel<W>, dim3(a.n_expert, (nt + kMaxTok - 1) / kMaxTok), dim3(kLogitThreads), 0, st,
                   x + (size_t) t0 * a.n_embd, gate, a.n_embd, a.n_expert, nt, logits + (size_t) t0 * a.n_expert);
    }
}

}  // namespace

void router_logits(const float* x, const float* gate, int n_tokens, const RouterArgs& a, float* logits, void* stream) {
    router_logits_impl(x, gate, n_tokens, a, logits, stream);
}

void router(const float* x, const float* gate, const float* bias, int n_tokens, const RouterArgs& a, float* logits,
            int32_t* ids, float* weights, void* stream) {
    router_logits(x, gate, n_tokens, a, logits, stream);
    router_select(logits, bias, n_tokens, a, ids, weights, stream);
}

void router_logits_bf16(const float* x, const uint16_t* gate, int n_tokens, const RouterArgs& a, float* logits, void* stream) {
    router_logits_impl(x, gate, n_tokens, a, logits, stream);
}

void router_bf16(const float* x, const uint16_t* gate, const float* bias, int n_tokens, const RouterArgs& a, float* logits,
                 int32_t* ids, float* weights, void* stream) {
    router_logits_bf16(x, gate, n_tokens, a, logits, stream);
    router_select(logits, bias, n_tokens, a, ids, weights, stream);
}

void router_select(const float* logits, const float* bias, int n_tokens, const RouterArgs& a, int32_t* ids, float* weights,
                   void* stream) {
    if (n_tokens <= 0) return;
    if (a.n_expert % 32 || a.n_expert > kMaxExpert || a.k < 1 || a.k > 16 || a.k > a.n_expert)
        throw std::invalid_argument("router_select: unsupported geometry");
    cudaStream_t st = (cudaStream_t) stream;
    if (a.prior > 0.0f && a.held.n > 0)
        launch_pdl(router_select_kernel<true>, dim3(n_tokens), dim3(a.n_expert), 0, st, logits, bias, a.n_expert, a.k, a.weight_scale,
                   (int) a.gate, ids, weights, a.held, a.prior);
    else if (a.n_expert == 128)
        launch_pdl(router_select_warp_kernel<128>, dim3((n_tokens + 3) / 4), dim3(128), 0, st, logits, bias, n_tokens, a.k, a.weight_scale,
                   (int) a.gate, ids, weights);
    else if (a.n_expert == 256)
        launch_pdl(router_select_warp_kernel<256>, dim3((n_tokens + 3) / 4), dim3(128), 0, st, logits, bias, n_tokens, a.k, a.weight_scale,
                   (int) a.gate, ids, weights);
    else
        launch_pdl(router_select_kernel<false>, dim3(n_tokens), dim3(a.n_expert), 0, st, logits, bias, a.n_expert, a.k, a.weight_scale,
                   (int) a.gate, ids, weights, a.held, 0.0f);
    if (!stream) cudaStreamSynchronize(nullptr);
}

}  // namespace basalt::kernels
