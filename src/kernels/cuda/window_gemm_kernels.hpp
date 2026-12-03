// src/kernels/cuda/window_gemm_kernels.hpp - the decode window products' kernel instantiations, one .cu per format.
// Adapted from Infernix (Ian Ranson and contributors), Apache-2.0: see THIRD_PARTY_LICENSES.
#pragma once

#include "window_gemm.cuh"

namespace basalt::kernels::wgemm::detail {

/// The kernel for windows of up to 8 (nt 1), 16 (nt 2) or 32 (nt 4) rows.  Every nt of a kind has the same block shape;
/// F8 with kw warps on K slices (window_gemm_sliced.cuh).
const Kernel& f8(int kw, int nt);
const Kernel& f8_tc(int kw, int nt);
const Kernel& f8_two_tc(int kw, int nt);
const Kernel& f8_two_wide_tc(int bt);
const Kernel& bf16(int nt);
const Kernel& q8(int nt);
const Kernel& nvfp4(int nt);
const Kernel& nvfp4_swiglu(int nt);
const Kernel& nvfp4_two_tc();
const Kernel& nvfp4_tc(int terms, int bt);

// C-10 P2 + Wave 3B v2: Batched quantizers (up to kMaxMatrices unique BF16 input arrays in one PDL launch).
void quantize_bf16_to_fp8(int n_unique, const uint16_t* const* src, uint8_t* const* dst, float* const* sc,
                          int T, int64_t K, cudaStream_t stream);
void quantize_bf16_to_fp8_two(int n_unique, const uint16_t* const* src, uint8_t* const* dst, float* const* sc,
                              int T, int64_t K, cudaStream_t stream);
void quantize_bf16_to_nvfp4_two(int n_unique, const uint16_t* const* src, uint8_t* const* codes, uint8_t* const* scales,
                                float* const* gs, int T, int64_t K, cudaStream_t stream);
void quantize_bf16_to_nvfp4_fast(int terms, int n_unique, const uint16_t* const* src, uint8_t* const* codes,
                                 uint8_t* const* scales, float* const* gs, int T, int64_t K, cudaStream_t stream);

template <int F, int RS, int NM, int CH, int ST, int NT, int MW> Kernel make_kernel() {
    using C = Cfg<F, RS, NM, CH, ST>;
    Kernel k;
    k.fn = wgemm_kernel<F, RS, NM, CH, ST, NT, MW>;
    k.threads = C::kThreads / MW;
    k.smem = C::kSmem;
    k.rs = RS;
    k.ch = CH;
    k.nm = NM;
    return k;
}

}  // namespace basalt::kernels::wgemm::detail
