// src/core/elastic_array.cpp - see elastic_array.hpp.
#include "basalt/core/elastic_array.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/vmm.hpp"

#include <cuda_runtime.h>

#include <algorithm>

namespace basalt::core {

namespace {
// The new bytes are zero before any other stream can read them (or async on `stream` when sync == false).
bool clear_extent(void* data, uint64_t bytes, bool& idle, void* stream = nullptr, bool sync = true) {
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const cudaError_t clear = cudaMemsetAsync(data, 0, bytes, st);
    if (!sync) {
        idle = false;
        return clear == cudaSuccess;
    }
    idle = cudaStreamSynchronize(st) == cudaSuccess;
    return clear == cudaSuccess && idle;
}
}  // namespace

ElasticArray::~ElasticArray() {
    if (!base_) return;
    if (plain_) {
        cudaFree(base_);
        return;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) return;
    for (const Extent& e : extents_) vmm::unmap(base_ + e.off, e.bytes, e.handle);
    vmm::release_range(base_, reserved_);
}

bool ElasticArray::open(uint64_t bytes, std::string& err, uint32_t step_granules) {
    if (bytes == 0) bytes = 1;
    if (vmm::supported()) {
        gran_ = vmm::granularity();
        step_ = gran_ * (step_granules > 0 ? step_granules : 1);
        if (gran_) {
            reserved_ = (bytes + gran_ - 1) / gran_ * gran_;
            base_ = vmm::reserve(reserved_);
            if (base_) return true;
        }
    }
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        err = "out of device memory for the array";
        return false;
    }
    bool idle = false;
    if (!clear_extent(p, bytes, idle)) {
        cudaFree(p);
        err = "cannot initialize the array";
        return false;
    }
    base_ = (uint8_t*) p;
    reserved_ = backed_ = phys_ = bytes;
    plain_ = true;
    return true;
}

uint64_t ElasticArray::growth_range(uint64_t lo, uint64_t hi) const {
    if (plain_ || hi <= lo || hi > reserved_ || gran_ == 0) return 0;
    const uint64_t w_lo = (lo / gran_) * gran_;
    const uint64_t w_hi = std::min(reserved_, (hi + step_ - 1) / step_ * step_);
    if (w_hi <= w_lo) return 0;
    uint64_t cur = w_lo, need = 0;
    for (const Extent& e : extents_) {
        const uint64_t e_end = e.off + e.bytes;
        if (e_end <= cur) continue;
        if (e.off >= w_hi) break;
        if (e.off > cur) need += e.off - cur;
        cur = std::max(cur, std::min(e_end, w_hi));
        if (cur >= w_hi) break;
    }
    if (cur < w_hi) need += w_hi - cur;
    return need;
}

uint64_t ElasticArray::growth(uint64_t bytes) const {
    return growth_range(0, bytes);
}

bool ElasticArray::covers(uint64_t lo, uint64_t hi) const {
    if (hi <= lo) return true;
    if (hi > reserved_) return false;
    if (plain_) return true;
    uint64_t cur = lo;
    for (const Extent& e : extents_) {
        const uint64_t e_end = e.off + e.bytes;
        if (e_end <= cur) continue;
        if (e.off > cur) return false;
        cur = e_end;
        if (cur >= hi) return true;
    }
    return cur >= hi;
}

uint64_t ElasticArray::backed_from(uint64_t lo) const {
    if (plain_) return reserved_;
    if (gran_ == 0) return 0;
    uint64_t cur = (lo / gran_) * gran_;
    for (const Extent& e : extents_) {
        const uint64_t e_end = e.off + e.bytes;
        if (e_end <= cur) continue;
        if (e.off > cur) break;
        cur = e_end;
    }
    return cur;
}

bool ElasticArray::ensure_range(uint64_t lo, uint64_t hi, uint64_t keep_free, std::string& err, void* stream, bool sync) {
    out_of_memory_ = false;
    if (unusable_) {
        err = "the array's backing is uncertain";
        return false;
    }
    if (hi <= lo) return true;
    if (hi > reserved_) {
        err = "the array is full";
        return false;
    }
    if (plain_) return true;
    const uint64_t w_lo = (lo / gran_) * gran_;
    const uint64_t w_hi = std::min(reserved_, (hi + step_ - 1) / step_ * step_);
    std::vector<std::pair<uint64_t, uint64_t>> gaps;
    uint64_t cur = w_lo, total_need = 0;
    for (const Extent& e : extents_) {
        const uint64_t e_end = e.off + e.bytes;
        if (e_end <= cur) continue;
        if (e.off >= w_hi) break;
        if (e.off > cur) {
            gaps.emplace_back(cur, e.off - cur);
            total_need += e.off - cur;
        }
        cur = std::max(cur, std::min(e_end, w_hi));
        if (cur >= w_hi) break;
    }
    if (cur < w_hi) {
        gaps.emplace_back(cur, w_hi - cur);
        total_need += w_hi - cur;
    }
    if (total_need == 0) {
        backed_ = std::max(backed_, w_hi);
        return true;
    }
    if (keep_free > 0) {
        uint64_t free_b = 0, total_b = 0;
        std::string why;
        if (!device_memory(-1, free_b, total_b, why)) {
            err = "cannot read the free device memory: " + why;
            return false;
        }
        if (free_b < total_need + keep_free) {
            vmm::drain_pool();
            if (!device_memory(-1, free_b, total_b, why)) {
                err = "cannot read the free device memory: " + why;
                return false;
            }
        }
        if (free_b < total_need + keep_free) {
            err = "the VRAM reserve of " + std::to_string(keep_free >> 20) + " MiB stays free";
            return false;
        }
    }
    // v19 W1 + v19x: Cap physical VMM extents so trim_below_no_sync(zc_end) reclaims root's duplicate [0, zc_end)
    // backing after promote_zc_block(). Per-visit arrays (reserved_ < 512 MiB, e.g. 16x FP8 KV) use single-step/2 MiB
    // extents to avoid 16x straddle waste; large unified NVFP4 slabs use <= 8 MiB extents.
    const uint64_t cap_bytes = reserved_ < (512ULL << 20) ? (2ULL << 20) : (8ULL << 20);
    const uint64_t max_extent = std::max<uint64_t>(step_, cap_bytes / gran_ * gran_);
    for (const auto& [gap_off, gap_n] : gaps) {
        uint64_t cur_off = gap_off;
        uint64_t rem = gap_n;
        while (rem > 0) {
            const uint64_t n = std::min(rem, max_extent);
            const unsigned long long h = vmm::map(base_ + cur_off, n, &out_of_memory_);
            if (!h) {
                unusable_ = !out_of_memory_;
                err = out_of_memory_ ? "out of device memory for the array" : "the array's new backing could not be mapped";
                return false;
            }
            bool idle = false;
            if (!clear_extent(base_ + cur_off, n, idle, stream, sync)) {
                if (!idle) {
                    auto it = std::lower_bound(extents_.begin(), extents_.end(), cur_off,
                                               [](const Extent& e, uint64_t v) { return e.off < v; });
                    extents_.insert(it, {cur_off, n, h});
                    phys_ += n;
                }
                unusable_ = !idle || !vmm::unmap(base_ + cur_off, n, h);
                err = "cannot initialize the array's new backing";
                return false;
            }
            auto it = std::lower_bound(extents_.begin(), extents_.end(), cur_off,
                                       [](const Extent& e, uint64_t v) { return e.off < v; });
            extents_.insert(it, {cur_off, n, h});
            phys_ += n;
            cur_off += n;
            rem -= n;
        }
    }
    backed_ = extents_.empty() ? 0 : extents_.back().off + extents_.back().bytes;
    return true;
}

bool ElasticArray::ensure(uint64_t bytes, uint64_t keep_free, std::string& err, void* stream, bool sync) {
    return ensure_range(0, bytes, keep_free, err, stream, sync);
}

bool ElasticArray::needs_trim(uint64_t bytes) const {
    return !unusable_ && !plain_ && base_ && !extents_.empty() && extents_.back().off >= bytes;
}

bool ElasticArray::needs_trim_below(uint64_t lo) const {
    if (unusable_ || plain_ || !base_ || extents_.empty() || gran_ == 0) return false;
    const uint64_t w_lo = (lo / gran_) * gran_;
    return extents_.front().off + extents_.front().bytes <= w_lo;
}

void ElasticArray::trim_no_sync(uint64_t bytes) {
    if (!needs_trim(bytes)) return;
    while (!extents_.empty() && extents_.back().off >= bytes) {
        const Extent& e = extents_.back();
        if (!vmm::unmap(base_ + e.off, e.bytes, e.handle)) {   // its record stays: the range is not reused
            unusable_ = true;
            break;
        }
        phys_ -= e.bytes;
        extents_.pop_back();
    }
    backed_ = extents_.empty() ? 0 : extents_.back().off + extents_.back().bytes;
}

void ElasticArray::trim(uint64_t bytes) {
    if (!needs_trim(bytes)) return;
    if (cudaDeviceSynchronize() != cudaSuccess) {   // a reader may still use what would go
        unusable_ = true;
        return;
    }
    trim_no_sync(bytes);
}

void ElasticArray::trim_below_no_sync(uint64_t lo) {
    if (!needs_trim_below(lo)) return;
    const uint64_t w_lo = (lo / gran_) * gran_;
    size_t drop = 0;
    while (drop < extents_.size() && extents_[drop].off + extents_[drop].bytes <= w_lo) {
        const Extent& e = extents_[drop];
        if (!vmm::unmap(base_ + e.off, e.bytes, e.handle)) {
            unusable_ = true;
            break;
        }
        phys_ -= e.bytes;
        ++drop;
    }
    if (drop > 0) extents_.erase(extents_.begin(), extents_.begin() + (ptrdiff_t) drop);
    backed_ = extents_.empty() ? 0 : extents_.back().off + extents_.back().bytes;
}

void ElasticArray::trim_below(uint64_t lo) {
    if (!needs_trim_below(lo)) return;
    if (cudaDeviceSynchronize() != cudaSuccess) {
        unusable_ = true;
        return;
    }
    trim_below_no_sync(lo);
}

std::vector<ElasticArray::StolenExtent> ElasticArray::peek_extents_below(uint64_t byte_end) const {
    std::vector<StolenExtent> out;
    if (!can_steal() || extents_.empty() || byte_end < gran_) return out;
    const uint64_t w_end = (byte_end / gran_) * gran_;
    uint64_t cur = 0;
    for (const Extent& e : extents_) {
        if (e.off != cur) break;
        if (e.off + e.bytes > w_end) break;
        if (e.handle == 0 || e.bytes == 0) break;
        out.push_back({e.off, e.bytes, e.handle});
        cur += e.bytes;
    }
    return out;
}

uint64_t ElasticArray::detach_stolen_prefix_no_sync(size_t count) {
    if (!can_steal() || count == 0 || count > extents_.size()) return 0;
    uint64_t detached = 0;
    size_t done = 0;
    while (done < count) {
        const Extent& e = extents_[done];
        if (!vmm::unmap_only_checked(base_ + e.off, e.bytes)) {
            unusable_ = true;
            break;
        }
        phys_ -= e.bytes;
        detached += e.bytes;
        ++done;
    }
    if (done > 0) extents_.erase(extents_.begin(), extents_.begin() + (ptrdiff_t) done);
    backed_ = extents_.empty() ? 0 : extents_.back().off + extents_.back().bytes;
    return detached;
}

uint64_t ElasticArray::steal_handles_below(uint64_t byte_end, std::vector<StolenExtent>& out, bool sync) {
    out.clear();
    if (!can_steal()) return 0;
    std::vector<StolenExtent> cand = peek_extents_below(byte_end);
    if (cand.empty()) return 0;
    if (sync && cudaDeviceSynchronize() != cudaSuccess) {
        unusable_ = true;
        return 0;
    }
    const size_t want = cand.size();
    const uint64_t detached = detach_stolen_prefix_no_sync(want);
    if (unusable_) {
        // Only hand back the prefix whose source mappings were actually detached.
        uint64_t acc = 0;
        for (const StolenExtent& s : cand) {
            if (acc + s.bytes > detached) break;
            out.push_back(s);
            acc += s.bytes;
        }
        return acc;
    }
    out = std::move(cand);
    return detached;
}

}  // namespace basalt::core
