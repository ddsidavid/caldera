// src/kernels/cuda/window_gemm.cu - see include/basalt/kernels/window_gemm.hpp: the activation packs, the plan and the
// dispatch to the kernel instantiations (window_gemm_f8.cu, window_gemm_nvfp4.cu).
// Adapted from Infernix (Ian Ranson and contributors), Apache-2.0: see THIRD_PARTY_LICENSES.
#include "window_gemm_kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <utility>

#include "basalt/log.hpp"

namespace basalt::kernels::wgemm {
namespace {

using detail::Args;
using detail::Kernel;

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}
[[noreturn]] void refuse(const char* what, const Call& c) {
    basalt::log::error("basalt", "window gemm: %s (%lld x %lld)", what, (long long) c.m[0].rows, (long long) c.K);
    std::exit(1);
}

// ---- activations

constexpr int kPackThreads = 512;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
// as dense_ops' block_sum (the same order, so norm_pack matches rms_norm_rows bit for bit)
__device__ __forceinline__ float block_sum(float v, float* red) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float t = 0.0f;
    for (int i = 0; i < nw; ++i) t += red[i];
    return t;
}
__device__ __forceinline__ uint16_t bf16_bits(float v) { return __bfloat16_as_ushort(__float2bfloat16_rn(v)); }

// The pack kernels start their dependents at once (the products stage weights meanwhile) and wait for their inputs.
__global__ void __launch_bounds__(256) pack_kernel(const float* x, int64_t ld_x, int64_t K, int64_t n, uint16_t* out) {
    pdl_launch_dependents();
    pdl_wait();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t t = i / K, c = i - t * K;
    out[i] = bf16_bits(x[t * ld_x + c]);
}

__device__ __forceinline__ float widen(float v) { return v; }
__device__ __forceinline__ float widen(uint16_t v) { return __bfloat162float(__ushort_as_bfloat16(v)); }

// A row of up to kPackHeld values a thread: its weights are read before the wait (they are constant) and its values once,
// kept in registers for the second pass; longer rows loop.  The sums and products are rms_norm_rows' in its order.
constexpr int kPackHeld = 16;
template <class X>
__global__ void __launch_bounds__(kPackThreads) norm_pack_kernel(const X* x, const float* __restrict__ w, float eps,
                                                                 int64_t K, uint16_t* out, float* xn) {
    __shared__ float red[32];
    pdl_launch_dependents();
    const int tid = threadIdx.x, bd = blockDim.x;
    const bool held = K <= (int64_t) kPackHeld * bd;
    const int n = held ? (int) (K > tid ? (K - tid + bd - 1) / bd : 0) : 0;   // this thread's values: tid + j * bd
    float wv[kPackHeld];
#pragma unroll
    for (int j = 0; j < kPackHeld; ++j) wv[j] = j < n ? w[tid + j * bd] : 0.0f;
    pdl_wait();
    const X* xr = x + (int64_t) blockIdx.x * K;
    float* yr = xn ? xn + (int64_t) blockIdx.x * K : nullptr;
    uint16_t* o = out + (int64_t) blockIdx.x * K;
    if (held) {
        float xv[kPackHeld];
#pragma unroll
        for (int j = 0; j < kPackHeld; ++j) xv[j] = j < n ? widen(xr[tid + j * bd]) : 0.0f;
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < kPackHeld; ++j)
            if (j < n) ss = fmaf(xv[j], xv[j], ss);
        const float inv = rsqrtf(block_sum(ss, red) / (float) K + eps);
#pragma unroll
        for (int j = 0; j < kPackHeld; ++j)
            if (j < n) {
                const float v = xv[j] * inv * wv[j];
                if (yr) yr[tid + j * bd] = v;
                o[tid + j * bd] = bf16_bits(v);
            }
        return;
    }
    float ss = 0.0f;
    for (int64_t c = tid; c < K; c += bd) ss = fmaf(widen(xr[c]), widen(xr[c]), ss);
    const float inv = rsqrtf(block_sum(ss, red) / (float) K + eps);
    for (int64_t c = tid; c < K; c += bd) {
        const float v = widen(xr[c]) * inv * w[c];
        if (yr) yr[c] = v;
        o[c] = bf16_bits(v);
    }
}

// ---- the plan

struct Plan {
    const Kernel* k = nullptr;
    int tiles = 0, ks = 1, cps = 0, nchunks = 0, grid = 1;
};

std::atomic<int> plan_dev{-1};   // plan_device

// the SM count of the device that plans (plan_device's, else the current one)
int sm_count() {
    static std::mutex mu;
    static std::map<int, int> known;
    int dev = plan_dev.load(std::memory_order_relaxed);
    if (dev < 0) cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lock(mu);
    const auto it = known.find(dev);
    if (it != known.end()) return it->second;
    int v = 0;
    cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev);
    return known[dev] = v > 0 ? v : 1;
}

// blocks of k that fit on the planning device at once: its blocks per SM (the same on every card of the architecture,
// read on the current one after raising the kernel's smem allowance there) times the planning device's SMs
int resident(const Kernel& k) {
    static std::mutex mu;
    static std::map<std::pair<int, const void*>, int> known;   // per device and kernel: blocks per SM
    int dev = 0;
    cudaGetDevice(&dev);
    int per_sm = 0;
    {
        std::lock_guard<std::mutex> lock(mu);
        const auto it = known.find({dev, (const void*) k.fn});
        if (it != known.end()) {
            per_sm = it->second;
        } else {
            // Raise max dynamic SMEM ceiling by kTop16SmemBytes (does not affect normal launch occupancy,
            // and ensures Epilogue::Top16 is CUDA-Graph-capture-safe without cudaFuncSetAttribute inside capture).
            const int ceil_smem = k.nm == 1 ? (k.smem + detail::kTop16SmemBytes) : k.smem;
            if (cudaFuncSetAttribute(k.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, ceil_smem) != cudaSuccess) {
                (void) cudaGetLastError();
                cudaFuncSetAttribute(k.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, k.smem);
            }
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k.fn, k.threads, k.smem);
            check("window gemm: occupancy");
            per_sm = known[{dev, (const void*) k.fn}] = std::max(1, per_sm);
        }
    }
    return per_sm * sm_count();
}

// An F8 call's warps per block (its K slices), from its shapes alone: more slices when its 16-row tiles are few
int f8_warps(const Call& c) {
    int64_t tiles = 0;
    for (int i = 0; i < c.n; ++i) tiles += (c.m[i].rows + 15) / 16;
    if (c.K % 512 == 0 && tiles < 512) return 8;
    return c.K % 256 == 0 ? 4 : 2;
}

const Kernel& kernel_for(const Call& c, int nt) {
    const bool swiglu = c.epi == Epilogue::SwiGLU;
    if (c.fmt != Format::Nvfp4 && swiglu) refuse("an FP8 or BF16 SwiGLU pair", c);
    if (c.fmt == Format::F8) return detail::f8(f8_warps(c), nt);
    if (c.fmt == Format::Bf16) return detail::bf16(nt);
    if (c.fmt == Format::Q8) return detail::q8(nt);
    return swiglu ? detail::nvfp4_swiglu(nt) : detail::nvfp4(nt);
}

// The slice count from the call's shapes, its row groups and the device alone (the T = 1..8 kernel's residency for every
// T): the fewest rounds of items over the resident blocks times the chunks an item streams, plus its share of the slices'
// sums.  A call of several groups takes no more slices than one group would (its workspace), so its rows' bits are those
// of any call of as many groups.
Plan plan_for(const Call& c, int groups = 1) {
    Plan p;
    p.k = &kernel_for(c, 1);
    const int nm = p.k->nm, rs = p.k->rs;
    p.tiles = 0;
    if (nm == 2) p.tiles = (int) ((c.m[0].rows + rs - 1) / rs);
    else
        for (int i = 0; i < c.n; ++i) p.tiles += (int) ((c.m[i].rows + rs - 1) / rs);
    p.nchunks = (int) (c.K / p.k->ch);
    if (c.fmt == Format::F8) {   // whole K in each block: one item a tile, no slices
        p.cps = p.nchunks;
        p.grid = p.tiles;
        return p;
    }
    const int64_t R = resident(*p.k);
    const int cb = c.fmt == Format::Q8 ? p.k->ch : c.fmt == Format::Bf16 ? 2 * p.k->ch : p.k->ch / 2;   // weight bytes per row per chunk
    const double sums = 1.0 + 64.0 / cb;   // an item's fixed cost in chunks: its pipeline turn and its slice's sums
    const int ks_max = groups > 1 ? plan_for(c).ks : std::min(p.nchunks, 64);
    double best = 1e30;
    for (int ks = 1; ks <= ks_max; ++ks) {
        const int cps = (p.nchunks + ks - 1) / ks, kse = (p.nchunks + cps - 1) / cps;
        if (kse != ks) continue;
        const int64_t items = (int64_t) p.tiles * kse * groups;
        // plus the tile's last block's walk over the slices' sums, about a quarter chunk a slice at 16 rows (40 slices
        // of a 256-row matrix cost 15.7 us at T = 16 against 7.7 at 10)
        const double tail = kse > 1 ? 0.25 * kse : 0.0;
        const double cost = (double) ((items + R - 1) / R) * (cps + (kse > 1 ? sums : 0.0)) + tail;
        if (cost < best - 1e-9) {
            best = cost;
            p.ks = kse;
            p.cps = cps;
        }
    }
    p.grid = (int) std::min<int64_t>((int64_t) p.tiles * p.ks * groups, R);
    return p;
}

int64_t part_rows(const Call& c) {
    if (c.epi == Epilogue::SwiGLU) return 2 * c.m[0].rows;
    int64_t r = 0;
    for (int i = 0; i < c.n; ++i) r += c.m[i].rows;
    return r;
}

// one thread per (row, 32-value block): the fp16 scale to the scale plane, the 32 codes to the code plane
__global__ void q8_planes_kernel(const uint8_t* __restrict__ src, int64_t rows, int64_t K, uint8_t* __restrict__ dst) {
    const int64_t nb = K / 32, i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * nb) return;
    const int64_t r = i / nb, b = i - r * nb;
    const uint8_t* blk = src + i * 34;
    uint8_t* codes = dst + r * K + b * 32;
    for (int k = 0; k < 32; ++k) codes[k] = blk[2 + k];
    uint8_t* sc = dst + rows * K + (r * nb + b) * 2;
    sc[0] = blk[0];
    sc[1] = blk[1];
}

// C-22: 1-CTA-per-row final reduction of Epilogue::Argmax tile partials (deterministic tie-break + optional c2f remap).
__global__ void __launch_bounds__(256) wgemm_argmax_reduce_kernel(const detail::ArgmaxPair* __restrict__ part, int tiles,
                                                                  int64_t valid_rows, const int32_t* __restrict__ c2f,
                                                                  int32_t* __restrict__ out) {
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    pdl_wait();
    pdl_launch_dependents();
    const int row = (int) blockIdx.x, tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const detail::ArgmaxPair* rp = part + (int64_t) row * tiles;
    float bv = __int_as_float(0xff800000);
    int32_t bi = 0x7fffffff;
    for (int i = tid; i < tiles; i += 256) {
        const detail::ArgmaxPair p = rp[i];
        if (p.val > bv || (p.val == bv && p.idx < bi)) { bv = p.val; bi = p.idx; }
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        bv = lane < 8 ? sv[lane] : __int_as_float(0xff800000);
        bi = lane < 8 ? si[lane] : 0x7fffffff;
#pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            const int32_t best = (bi < valid_rows) ? bi : 0;
            out[row] = c2f ? c2f[best] : best;
        }
    }
}

}  // namespace

void q8_planes(const void* blocks, int64_t rows, int64_t K, void* planes, void* stream) {
    if (K % 32 != 0) refuse("Q8 planes of K not a multiple of 32", Call{});
    const int64_t n = rows * (K / 32);
    q8_planes_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>((const uint8_t*) blocks, rows, K, (uint8_t*) planes);
    check("window gemm: q8 planes");
}

std::size_t act_bytes(int64_t K) { return (size_t) kRows * K * sizeof(uint16_t); }

void pack(const float* x, int64_t ld_x, int64_t K, int T, void* act, void* stream) {
    if (T <= 0) return;
    const int64_t n = (int64_t) T * K;
    launch_pdl(pack_kernel, dim3((unsigned) ((n + 255) / 256)), dim3(256), 0, (cudaStream_t) stream, x, ld_x, K, n, (uint16_t*) act);
    check("window gemm: pack");
}

void norm_pack(const float* x, const float* w, float eps, int64_t K, int T, void* act, float* xn, void* stream) {
    if (T <= 0) return;
    launch_pdl(norm_pack_kernel<float>, dim3(T), dim3(kPackThreads), 0, (cudaStream_t) stream, x, w, eps, K, (uint16_t*) act, xn);
    check("window gemm: norm_pack");
}

void norm_pack(const uint16_t* x, const float* w, float eps, int64_t K, int T, void* act, float* xn, void* stream) {
    if (T <= 0) return;
    launch_pdl(norm_pack_kernel<uint16_t>, dim3(T), dim3(kPackThreads), 0, (cudaStream_t) stream, x, w, eps, K, (uint16_t*) act, xn);
    check("window gemm: norm_pack");
}

void plan_device(int device) { plan_dev.store(device, std::memory_order_relaxed); }

int sm_major() {
    static std::mutex mu;
    static std::map<int, int> known;
    int dev = 0;
    cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lock(mu);
    const auto it = known.find(dev);
    if (it != known.end()) return it->second;
    int v = 0;
    cudaDeviceGetAttribute(&v, cudaDevAttrComputeCapabilityMajor, dev);
    return known[dev] = v;
}

// C-10 P2 & Wave 2A (v20) Safe Precision-Ladder:
//   bit 0 (1):  legacy FP8-1 (1-term E4M3)
//   bit 1 (2):  legacy NVFP4-2 (BT=32)
//   bit 2 (4):  FP8-2 (2-term residual E4M3, 0.07% RMS = 2.4x cleaner than BF16, wide non-sliced 2D tile)
//   bit 3 (8):  NVFP4-v2 (fast 1-pass quant + ST>=3 BT in {16,32,64,128})
//   bit 4 (16): NVFP4-3 (0.08% RMS <= BF16) on high_precision Coda (l>=18) & LM Head at all T >= min_t
//   bit 5 (32): NVFP4-3 on ALL Format::Nvfp4 GEMMs (exact all-<BF16 mode)
//   bit 6 (64): v20 Safe Precision-Ladder (SWA proj_qkv K<=2304 -> NVFP4-2; spiky SWA out_proj K>2304 + Coda +
//               LM Head N>65536 -> NVFP4-3; Full-Attn F8 -> FP8-2; allow_hp3 at T >= 8 with BT=128 LM Head)
// Strictly opt-in (default 0 -> 164/164 bitwise Stock Basalt 0.6.0).
//   =1 -> legacy (3), =2/=v2 -> v19 ladder (28), =3/=v3/=safe -> v20 safe ladder (92), =exact/=all_hp3 -> all-3term (60).
int dense_tc_p2_mode() {
    if (sm_major() < 10) return 0;
    const char* s = std::getenv("BASALT_PATHB_DENSE_TC_P2");
    if (!s || !*s || std::strcmp(s, "0") == 0 || std::strcmp(s, "off") == 0) return 0;
    if (std::strcmp(s, "2") == 0 || std::strcmp(s, "v2") == 0 || std::strcmp(s, "v2_all") == 0) return 28;
    if (std::strcmp(s, "3") == 0 || std::strcmp(s, "v3") == 0 || std::strcmp(s, "safe") == 0) return 92;
    if (std::strcmp(s, "exact") == 0 || std::strcmp(s, "all_hp3") == 0) return 60;
    if (std::strcmp(s, "v2_swa") == 0 || std::strcmp(s, "fp4_2") == 0) return 8;
    if (std::strcmp(s, "fp8_2") == 0) return 4;
    if (std::strcmp(s, "fp4_v2") == 0) return 24;
    if (std::strcmp(s, "fp4_3") == 0) return 56;
    if (std::strcmp(s, "fp8") == 0) return 1;
    if (std::strcmp(s, "fp4") == 0) return 2;
    return 3;
}

int dense_tc_p2_min_t(int tc_mode) {
    const char* s = std::getenv("BASALT_PATHB_DENSE_TC_MIN_T");
    if (s && *s) {
        const int v = std::atoi(s);
        if (v > 0) return v;
    }
    return (tc_mode & 64) != 0 ? 8 : 32;
}

bool dense_tc_tma_evict_enabled(int tc_mode) {
    const char* s = std::getenv("BASALT_PATHB_DENSE_TC_TMA_EVICT");
    if (s && *s) return std::strcmp(s, "0") != 0 && std::strcmp(s, "off") != 0;
    return (tc_mode & 64) != 0;
}

size_t dense_tc_p2_group_floats(const Call& c) {
    if (c.K <= 0 || c.n <= 0) return 0;
    const size_t fp8_codes_b = ((size_t) 2 * (size_t) kRows * (size_t) c.K + 255) & ~(size_t) 255;
    const size_t fp8_sc_b = ((size_t) 2 * (size_t) kRows * sizeof(float) + 255) & ~(size_t) 255;
    const size_t fp8_floats = ((size_t) c.n * (fp8_codes_b + fp8_sc_b) + sizeof(float) - 1) / sizeof(float);
    if (c.fmt == Format::F8) {
        return fp8_floats;
    }
    if (c.fmt == Format::Nvfp4) {
        // Reserve for 3-term NVFP4-3 (3*(K/2) codes + 3*(K/16) scales + 1 float gs per row), and cover F8 c.n==3 QKV probes.
        const size_t codes_b = ((size_t) 3 * (size_t) kRows * (size_t) (c.K / 2) + 255) & ~(size_t) 255;
        const size_t scales_b = ((size_t) 3 * (size_t) kRows * (size_t) (c.K / 16) + 255) & ~(size_t) 255;
        const size_t gs_b = ((size_t) kRows * sizeof(float) + 255) & ~(size_t) 255;
        const size_t fp4_floats = ((size_t) c.n * (codes_b + scales_b + gs_b) + sizeof(float) - 1) / sizeof(float);
        return c.n == 3 ? std::max(fp4_floats, fp8_floats) : fp4_floats;
    }
    return 0;
}

void workspace_need(const Call& c, std::size_t& partial_floats, std::size_t& tickets) {
    const Plan p = plan_for(c);
    partial_floats = p.ks > 1 ? (size_t) p.ks * kRows * part_rows(c) : 0;
    if (dense_tc_p2_mode() != 0 && (c.fmt == Format::F8 || c.fmt == Format::Nvfp4)) {
        partial_floats = std::max(partial_floats, dense_tc_p2_group_floats(c));
    }
    tickets = p.ks > 1 ? (size_t) p.tiles : 0;
}

void gemm(const Call& c, const void* act, int T, const Workspace& ws, void* stream) {
    if (T <= 0) return;
    const int groups = (T + kRows - 1) / kRows;
    // C-10 P1: Multi-group FP8 (T > kRows) runs in one persistent launch inside wgemm_sliced_kernel!
    const Plan p = plan_for(c, groups);
    if (c.n < 1 || c.n > kMaxMatrices || (c.epi == Epilogue::SwiGLU && (c.n != 2 || c.m[1].rows != c.m[0].rows)))
        refuse("matrices", c);
    if (c.epi == Epilogue::Argmax && (c.n != 1 || c.argmax_out == nullptr || c.argmax_scratch == nullptr))
        refuse("argmax epilogue requires n==1, argmax_out, and argmax_scratch", c);
    if (c.epi == Epilogue::Top16 && (c.fmt != Format::Nvfp4 || c.n != 1 || T > 16 || c.top16_part == nullptr))
        refuse("top16 epilogue requires NVFP4, n==1, T<=16, and top16_part", c);
    if (c.act_out && c.epi != Epilogue::SwiGLU) refuse("bf16 rows out of a product other than SwiGLU", c);
    if (c.K % p.k->ch != 0) refuse("K is not a multiple of the chunk", c);
    for (int i = 0; i < c.n; ++i) {
        if (((uintptr_t) c.m[i].w & 15) != 0) refuse("unaligned matrix", c);
        if (c.fmt == Format::Nvfp4 && c.m[i].rows % 128 != 0) refuse("NVFP4 rows not a multiple of 128", c);
        if (c.m[i].row_scales && c.fmt != Format::F8) refuse("a scale per row on a matrix other than F8", c);
    }
    const int64_t pr = part_rows(c);
    Plan pl = p;
    if (c.epi == Epilogue::Top16) {
        pl.ks = 1;
        pl.cps = pl.nchunks;
        pl.grid = top16_chunks(c.m[0].rows);
    }
    const int tc_mode = dense_tc_p2_mode();
    bool act_aligned = true;
    for (int i = 0; i < c.n; ++i) {
        if (((uintptr_t) (c.m[i].act ? c.m[i].act : act) & 15) != 0) act_aligned = false;
    }
    const bool tc_candidate = tc_mode != 0 && act_aligned && T >= dense_tc_p2_min_t(tc_mode) &&
                              c.epi != Epilogue::SwiGLU && c.epi != Epilogue::Top16 &&
                              (c.K % 128) == 0 && ws.partial != nullptr && (c.fmt == Format::F8 || c.fmt == Format::Nvfp4);
    if (!tc_candidate && pl.ks > 1 && ((size_t) groups * pl.ks * kRows * pr > ws.partial_floats || (size_t) groups * pl.tiles > ws.tickets_n))
        refuse("workspace too small", c);
    const Kernel& k = kernel_for(c, T > 32 ? 8 : T > 16 ? 4 : T > 8 ? 2 : 1);   // 8-column tiles; a row's sums are the same in any
    resident(k);   // its smem allowance
    Args a{};
    int t0 = 0;
    int64_t off = 0;
    for (int i = 0; i < c.n; ++i) {
        a.w[i] = c.m[i].w;
        a.sp[i] = c.m[i].scales ? c.m[i].scales : c.m[i].w + c.m[i].rows * (c.fmt == Format::Q8 ? c.K : c.K / 2);
        a.rows[i] = c.m[i].rows;
        a.valid_rows[i] = c.m[i].valid_rows > 0 ? std::min(c.m[i].valid_rows, c.m[i].rows) : c.m[i].rows;
        a.scale[i] = c.m[i].scale;
        a.row_scales[i] = c.m[i].row_scales;
        a.y[i] = c.m[i].y;
        a.y16[i] = c.m[i].y16;
        a.ld_y[i] = c.m[i].ld_y;
        a.act[i] = (const uint16_t*) (c.m[i].act ? c.m[i].act : act);
        a.row_off[i] = off;
        a.tile0[i] = t0;
        off += c.m[i].rows;
        if (c.epi != Epilogue::SwiGLU) t0 += (int) ((c.m[i].rows + k.rs - 1) / k.rs);
    }
    a.tile0[c.n] = c.epi == Epilogue::SwiGLU ? pl.tiles : t0;
    a.n = c.epi == Epilogue::SwiGLU ? 1 : c.n;
    a.K = c.K;
    a.part_rows = pr;
    a.T = T;
    a.groups = groups;
    a.evict_w = c.evict_w ? 1 : 0;
    a.softcap = c.softcap;
    a.inv_softcap = c.softcap > 0.0f ? (1.0f / c.softcap) : 0.0f;
    a.tiles = pl.tiles;
    a.ks = pl.ks;
    a.cps = pl.cps;
    a.nchunks = pl.nchunks;
    a.epi = (int) c.epi;
    a.act_out = (uint16_t*) c.act_out;
    a.partial = ws.partial;
    a.tickets = ws.tickets;
    a.argmax_part = static_cast<detail::ArgmaxPair*>(c.argmax_scratch);
    a.top16_part = static_cast<float2*>(c.top16_part);
    a.top16_lse = static_cast<float2*>(c.top16_lse);

    // C-10 P2: Strictly opt-in native SM120 FP8-TC (504 TFLOPS) and TWO=true NVFP4-TC (1,008 TFLOPS eff.) for T >= min_t.
    if (tc_candidate) {
        const uint16_t* u_src[kMaxMatrices] = {};
        int u_idx[kMaxMatrices] = {};
        int n_unique = 0;
        for (int i = 0; i < c.n; ++i) {
            int found = -1;
            for (int u = 0; u < n_unique; ++u) {
                if (u_src[u] == a.act[i]) { found = u; break; }
            }
            if (found < 0) {
                found = n_unique++;
                u_src[found] = a.act[i];
            }
            u_idx[i] = found;
        }
        const size_t ws_bytes = ws.partial_floats * sizeof(float);
        uint8_t* scr = reinterpret_cast<uint8_t*>(ws.partial);
        if (c.fmt == Format::F8 && (tc_mode & 5) != 0) {
            const bool use_fp8_two = (tc_mode & 4) != 0;
            const size_t t_mult = use_fp8_two ? 2u : 1u;
            const size_t codes_b = (t_mult * (size_t) T * (size_t) c.K + 255) & ~(size_t) 255;
            const size_t sc_b = (t_mult * (size_t) T * sizeof(float) + 255) & ~(size_t) 255;
            if ((size_t) n_unique * (codes_b + sc_b) <= ws_bytes) {
                uint8_t* u_dst[kMaxMatrices] = {};
                float* u_sc[kMaxMatrices] = {};
                size_t off_b = 0;
                for (int u = 0; u < n_unique; ++u) {
                    u_dst[u] = scr + off_b;
                    off_b += codes_b;
                    u_sc[u] = reinterpret_cast<float*>(scr + off_b);
                    off_b += sc_b;
                }
                if (use_fp8_two) {
                    detail::quantize_bf16_to_fp8_two(n_unique, u_src, u_dst, u_sc, T, c.K, (cudaStream_t) stream);
                } else {
                    detail::quantize_bf16_to_fp8(n_unique, u_src, u_dst, u_sc, T, c.K, (cudaStream_t) stream);
                }
                for (int i = 0; i < c.n; ++i) {
                    a.act_q[i] = u_dst[u_idx[i]];
                    a.act_sc[i] = u_sc[u_idx[i]];
                }
                if (use_fp8_two) {
                    int64_t total_out_rows = 0;
                    int tc_t0 = 0;
                    for (int i = 0; i < c.n; ++i) {
                        total_out_rows += c.m[i].rows;
                        a.tile0[i] = tc_t0;
                        tc_t0 += (int) ((c.m[i].rows + 63) / 64);
                    }
                    a.tile0[c.n] = tc_t0;
                    a.tiles = tc_t0;
                    const int bt = (T <= 16) ? 16
                                 : ((T > 64 && (total_out_rows >= 16384 || T >= 384))
                                        ? 128
                                        : ((T > 32 && tc_t0 * ((T + 63) / 64) >= 320) ? 64 : 32));
                    const Kernel& k_tc = detail::f8_two_wide_tc(bt);
                    resident(k_tc);
                    const int tok_tiles = (T + bt - 1) / bt;
                    launch_pdl(k_tc.fn, dim3((unsigned) (tc_t0 * tok_tiles)), dim3((unsigned) k_tc.threads),
                               (size_t) k_tc.smem, (cudaStream_t) stream, a);
                    if (c.epi == Epilogue::Argmax) {
                        launch_pdl(wgemm_argmax_reduce_kernel, dim3((unsigned) T), dim3(256), 0, (cudaStream_t) stream,
                                   (const detail::ArgmaxPair*) a.argmax_part, tc_t0, a.valid_rows[0], c.argmax_c2f, c.argmax_out);
                    }
                } else {
                    const int fw = f8_warps(c);
                    const Kernel& k_tc = detail::f8_tc(fw, T > 32 ? 8 : 4);
                    resident(k_tc);
                    launch_pdl(k_tc.fn, dim3((unsigned) pl.tiles), dim3((unsigned) k_tc.threads), (size_t) k_tc.smem,
                               (cudaStream_t) stream, a);
                    if (c.epi == Epilogue::Argmax) {
                        launch_pdl(wgemm_argmax_reduce_kernel, dim3((unsigned) T), dim3(256), 0, (cudaStream_t) stream,
                                   (const detail::ArgmaxPair*) a.argmax_part, pl.tiles, a.valid_rows[0], c.argmax_c2f, c.argmax_out);
                    }
                }
                check(use_fp8_two ? "window gemm/fp8_two_tc" : "window gemm/fp8_tc");
                return;
            }
        } else if (c.fmt == Format::Nvfp4 && (tc_mode & 10) != 0) {
            const bool use_v2 = (tc_mode & 8) != 0;
            const bool allow_hp3 = (tc_mode & 16) != 0;
            const bool force_3term = (tc_mode & 32) != 0;
            const bool safe_out_hp3 = (tc_mode & 64) != 0;
            int64_t total_out_rows = 0;
            for (int i = 0; i < c.n; ++i) total_out_rows += c.m[i].rows;
            const bool is_lm_head = total_out_rows > 65536;
            const bool is_spiky_out = c.K > 2304;   // SWA out_proj (K=3072, up to 200x head-sink crest)
            const bool is_full_qkv = (c.n == 3 && total_out_rows > 8704);   // Belt-and-suspenders Full-Attn proj_qkv (8960 > 8704)
            const bool need_hp3 = c.high_precision || (safe_out_hp3 && (is_spiky_out || is_lm_head || is_full_qkv));
            if (use_v2 && need_hp3 && !allow_hp3 && !force_3term && T < 512) {
                // Only reached under explicit v2_swa / fp4_2 ablation modes.
            } else {
            const int terms = (force_3term || (use_v2 && need_hp3)) ? 3 : 2;
            // Tight BT selection: BT=16 (T<=16), BT=32 (T<=32), BT=64 (QKV/O & T<=64), BT=128 (LM Head T>64 or T>=384).
            const int bt = !use_v2 ? 32
                         : (T <= 16 ? 16
                          : (T <= 32 ? 32
                           : ((T > 64 && (total_out_rows >= 16384 || T >= 384)) ? 128 : 64)));
            const size_t codes_b = ((size_t) terms * (size_t) T * (size_t) (c.K / 2) + 255) & ~(size_t) 255;
            const size_t scales_b = ((size_t) terms * (size_t) T * (size_t) (c.K / 16) + 255) & ~(size_t) 255;
            const size_t gs_b = ((size_t) T * sizeof(float) + 255) & ~(size_t) 255;
            if ((size_t) n_unique * (codes_b + scales_b + gs_b) <= ws_bytes) {
                uint8_t* u_codes[kMaxMatrices] = {};
                uint8_t* u_scales[kMaxMatrices] = {};
                float* u_gs[kMaxMatrices] = {};
                size_t off_b = 0;
                for (int u = 0; u < n_unique; ++u) {
                    u_codes[u] = scr + off_b;
                    off_b += codes_b;
                    u_scales[u] = scr + off_b;
                    off_b += scales_b;
                    u_gs[u] = reinterpret_cast<float*>(scr + off_b);
                    off_b += gs_b;
                }
                detail::quantize_bf16_to_nvfp4_fast(terms, n_unique, u_src, u_codes, u_scales, u_gs, T, c.K, (cudaStream_t) stream);
                const Kernel& k_tc = detail::nvfp4_tc(terms, bt);
                resident(k_tc);
                int tc_t0 = 0;
                for (int i = 0; i < c.n; ++i) {
                    a.act_q[i] = u_codes[u_idx[i]];
                    a.act_qs[i] = u_scales[u_idx[i]];
                    a.act_sc[i] = u_gs[u_idx[i]];
                    a.tile0[i] = tc_t0;
                    tc_t0 += (int) ((c.m[i].rows + k_tc.rs - 1) / k_tc.rs);
                }
                a.tile0[c.n] = tc_t0;
                a.tiles = tc_t0;
                a.evict_w = (c.evict_w && dense_tc_tma_evict_enabled(tc_mode)) ? 1 : 0;
                const int tok_tiles = (T + bt - 1) / bt;
                launch_pdl(k_tc.fn, dim3((unsigned) (tc_t0 * tok_tiles)), dim3((unsigned) k_tc.threads), (size_t) k_tc.smem,
                           (cudaStream_t) stream, a);
                if (c.epi == Epilogue::Argmax) {
                    launch_pdl(wgemm_argmax_reduce_kernel, dim3((unsigned) T), dim3(256), 0, (cudaStream_t) stream,
                               (const detail::ArgmaxPair*) a.argmax_part, tc_t0, a.valid_rows[0], c.argmax_c2f, c.argmax_out);
                }
                check(terms >= 3 ? "window gemm/nvfp4_three_tc" : "window gemm/nvfp4_two_tc");
                return;
            }
            }
        }
    }

    if (pl.ks > 1 && ((size_t) groups * pl.ks * kRows * pr > ws.partial_floats || (size_t) groups * pl.tiles > ws.tickets_n))
        refuse("workspace too small", c);
    const size_t smem_bytes = (size_t) k.smem + (c.epi == Epilogue::Top16 ? (size_t) detail::kTop16SmemBytes : 0u);
    launch_pdl(k.fn, dim3((unsigned) pl.grid), dim3((unsigned) k.threads), smem_bytes,
               (cudaStream_t) stream, a);
    if (c.epi == Epilogue::Argmax) {
        launch_pdl(wgemm_argmax_reduce_kernel, dim3((unsigned) T), dim3(256), 0, (cudaStream_t) stream,
                   (const detail::ArgmaxPair*) a.argmax_part, pl.tiles, a.valid_rows[0], c.argmax_c2f, c.argmax_out);
    }
    check("window gemm");
}

}  // namespace basalt::kernels::wgemm
