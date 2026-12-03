// include/basalt/core/elastic_array.hpp - a device array that reserves its whole address range up front and backs it with
// physical memory as it is used. The address never moves, so kernel arguments and captured graphs stay valid.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

class ElasticArray {
public:
    ElasticArray() = default;
    ~ElasticArray();
    ElasticArray(const ElasticArray&) = delete;
    ElasticArray& operator=(const ElasticArray&) = delete;

    /// Reserves `bytes` of address space; a grow maps whole steps of `step_granules` allocation granules. Without virtual
    /// memory management the whole array is allocated at once.
    bool open(uint64_t bytes, std::string& err, uint32_t step_granules = 4);
    /// Backs at least the first `bytes` bytes (rounded up to the allocation granularity; the new bytes are zeroed).
    /// False with `err` when the device has no memory for them with `keep_free` left; what was backed stays.
    bool ensure(uint64_t bytes, uint64_t keep_free, std::string& err, void* stream = nullptr, bool sync = true);
    /// Backs only the unmapped granules intersecting `[lo, hi)` (rounded down to gran_ / up to step_), leaving lower
    /// shared-prefix virtual addresses unmapped to save physical VRAM on zero-copy child slots.
    /// C-09: With `sync == false`, zeros new extents asynchronously on `stream` (caller orders readers on `stream`).
    bool ensure_range(uint64_t lo, uint64_t hi, uint64_t keep_free, std::string& err, void* stream = nullptr, bool sync = true);
    /// The device bytes ensure(bytes) would back beyond what is backed now (its rounding included); 0 when it backs nothing.
    uint64_t growth(uint64_t bytes) const;
    /// The device bytes ensure_range(lo, hi) would physically map; 0 when already covered.
    uint64_t growth_range(uint64_t lo, uint64_t hi) const;
    /// True when every byte in `[lo, hi)` is physically mapped.
    bool covers(uint64_t lo, uint64_t hi) const;
    /// Highest contiguous byte offset backed starting from `lo` (aligned down to gran_).
    uint64_t backed_from(uint64_t lo) const;
    /// Gives back the whole allocations that lie past `bytes` (the device is synchronised first); the address range stays.
    /// Nothing is released when the device cannot be confirmed idle or the array's backing is uncertain.
    void trim(uint64_t bytes);
    /// Gives back whole allocations strictly below `lo` (aligned down to gran_), leaving `[w_lo, backed_)` intact.
    void trim_below(uint64_t lo);
    /// C-09: Non-synchronizing variants for callers that already hoisted ONE cudaDeviceSynchronize() outside a loop.
    bool needs_trim(uint64_t bytes) const;
    bool needs_trim_below(uint64_t lo) const;
    void trim_no_sync(uint64_t bytes);
    void trim_below_no_sync(uint64_t lo);
    /// Wave 1B: Physical VMM extent descriptor transferred out of an ElasticArray without D2D copy.
    struct StolenExtent {
        uint64_t off = 0;
        uint64_t bytes = 0;
        unsigned long long handle = 0;
    };
    /// True when this array is VMM-backed and healthy enough for physical handle transfer.
    bool can_steal() const { return !unusable_ && !plain_ && base_ != nullptr && gran_ > 0; }
    uint64_t granularity() const { return gran_; }
    /// Returns the contiguous prefix of whole extents starting at offset 0 lying strictly within `[0, floor_gran(byte_end))`.
    /// Never includes an extent that straddles `byte_end`. Does not modify the array.
    std::vector<StolenExtent> peek_extents_below(uint64_t byte_end) const;
    /// Unmaps (without releasing handles) and detaches the first `count` extents after the caller has already
    /// mapped their handles elsewhere and synchronized the owning stream. Returns total bytes detached.
    uint64_t detach_stolen_prefix_no_sync(size_t count);
    /// Combined helper: peeks whole contiguous extents strictly below `byte_end`, optionally syncs the device,
    /// detaches them via `unmap_only_checked`, and appends them to `out`. Returns total bytes stolen.
    uint64_t steal_handles_below(uint64_t byte_end, std::vector<StolenExtent>& out, bool sync = false);
    /// False once a new extent's map, clear or release could not be confirmed: the array is not grown or trimmed again.
    bool usable() const { return !unusable_; }
    /// The last ensure failed only because the device lacked the memory (nothing was mapped).
    bool out_of_memory() const { return out_of_memory_; }
    uint8_t* data() const { return base_; }
    uint64_t backed() const { return backed_; }
    /// Total physical device bytes currently mapped across all extents (<= backed_ when sparse).
    uint64_t physical() const { return phys_; }
    uint64_t capacity() const { return reserved_; }

private:
    struct Extent {
        uint64_t off, bytes;
        unsigned long long handle;
    };
    uint8_t* base_ = nullptr;
    uint64_t reserved_ = 0, backed_ = 0, phys_ = 0, gran_ = 0, step_ = 0;
    bool unusable_ = false;   // a map, clear or release could not be confirmed: the range's backing is not known
    bool out_of_memory_ = false;
    bool plain_ = false;   // one cudaMalloc, no virtual memory
    std::vector<Extent> extents_;
};

}  // namespace basalt::core
