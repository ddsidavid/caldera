// src/program/serve/batch_plan.hpp - how a round's windows share a batch's rows (header-only, no GPU).
#pragma once

#include "basalt/kernels/window_segs.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <utility>
#include <vector>

namespace basalt::program::serve {

/// The drafts to ask for the next window: up to one more than the window just verified used (at least 2), so a chained
/// drafter's long window grows a row at a time where its drafts pay.  A block drafter makes its whole block in one pass and
/// offers every draft of it; the drafts read back are as many as the session made.
inline int drafts_ahead(int T, int most) {
    if (most <= 1) return 0;
    return std::clamp(std::max(T, 2), 1, most - 1);
}

/// The most rows each active slot's window may take in a batch of `cap` rows. joint[i][k] is the chance slot i's drafts
/// 0..k are all kept. With no more slots than rows, one pass serves them all: each slot takes one row, then each further
/// row goes to the slot whose next draft is likeliest kept (the earlier slot on a tie), and rows no draft wants go round
/// the slots in turn (a lookup proposal may still take them). With more slots than rows each may take the cap.
inline std::vector<int> batch_shares(const std::vector<std::vector<double>>& joint, int cap) {
    const size_t n = joint.size();
    if (n == 0) return {};
    if ((int) n > cap) return std::vector<int>(n, cap);
    std::vector<int> rows(n, 1);
    int left = cap - (int) n;
    for (; left > 0; --left) {
        size_t best = n;
        for (size_t i = 0; i < n; ++i) {
            const size_t k = (size_t) rows[i] - 1;   // the draft its next row would verify
            if (k < joint[i].size() && joint[i][k] > 0 && (best == n || joint[i][k] > joint[best][(size_t) rows[best] - 1])) best = i;
        }
        if (best == n) break;
        ++rows[best];
    }
    for (size_t i = 0; left > 0; i = (i + 1) % n, --left) ++rows[i];
    return rows;
}

/// Drafts with stated chances in a batch round: each slot verifies its leading drafts while the chance that all of them
/// are kept stays above kConfident x the busy share of the slots (with fewer slots busy a round's tokens fall while a row
/// costs about the same), at least kSpecMin and at most kSpecMax of them (as many as it has). After ingine-batch's
/// batch_engine.cpp (Apache-2.0).
constexpr double kConfident = 0.5;
constexpr int kSpecMin = 2, kSpecMax = 4;

/// The rows of each slot's window by that rule (joint[i][k]: the chance slot i's drafts 0..k are all kept; `slots` the
/// batch slots there are), within `cap`: past it the least likely drafts beyond each slot's first kSpecMin come off first,
/// then a row at a time from the slot with most, the later slot on a tie, down to one each. With more slots than rows
/// each may take the cap.
inline std::vector<int> batch_confident_shares(const std::vector<std::vector<double>>& joint, int slots, int cap) {
    const size_t n = joint.size();
    if (n == 0) return {};
    if ((int) n > cap) return std::vector<int>(n, cap);
    const double theta = std::max(0.05, kConfident * (double) n / (double) std::max<size_t>(n, (size_t) slots));
    std::vector<int> rows(n, 1);
    int total = 0;
    for (size_t i = 0; i < n; ++i) {
        int k = 0;
        while (k < kSpecMax && k < (int) joint[i].size() && (joint[i][(size_t) k] > theta || k < kSpecMin)) ++k;
        rows[i] = 1 + k;
        total += rows[i];
    }
    while (total > cap) {   // the least likely draft past the first kSpecMin of its slot, the later slot on a tie
        size_t worst = n;
        for (size_t i = 0; i < n; ++i)
            if (rows[i] - 1 > kSpecMin && (worst == n || joint[i][(size_t) rows[i] - 2] <= joint[worst][(size_t) rows[worst] - 2])) worst = i;
        if (worst == n) break;
        --rows[worst];
        --total;
    }
    while (total > cap) {
        size_t most = 0;
        for (size_t i = 1; i < n; ++i)
            if (rows[i] >= rows[most]) most = i;
        --rows[most];
        --total;
    }
    return rows;
}

/// Wave 3A: Opt-in gate enabling 512-row batch decode buckets (`BASALT_PATHB_BATCH_ROWS_512=1`, default OFF -> 320 cap).
inline bool batch_rows_512_enabled() {
    const char* s = std::getenv("BASALT_PATHB_BATCH_ROWS_512");
    return s && std::strcmp(s, "1") == 0;
}

/// Wave 3A: Clamps compiled `max_rows` (e.g. `kBatchRows`) to 320 when Default-OFF and up to 512 when enabled.
inline int effective_batch_rows_cap(int compiled_max_rows) {
    const int lim = batch_rows_512_enabled() ? 512 : 320;
    return std::max(0, std::min(compiled_max_rows, lim));
}

/// Wave 3A: Per-slot verify row cap — stays `min(cap, kSpecMax + 1)` (=5) for `cap <= 320` (preserving stock behavior),
/// and unlocks up to `cap / n_act` (8 rows/slot at N=64, cap=512) when `cap > 320`.
inline int batch_per_slot_cap(int cap, int n_act) {
    if (cap <= 320) return std::min(cap, kSpecMax + 1);
    const int fair = cap / std::max(1, n_act);
    return std::min(cap, std::max(kSpecMax + 1, fair));
}

/// C-07 + Wave 3A: Regime-aware CUDA Graph bucketed row allocation (deletes blind zero-prob round-robin leftover,
/// enforces `p_min` threshold by compute-vs-BW regime, and snaps total rows into stable CUDA Graph buckets).
/// Preserves exact legacy 5-bucket `{64, 128, 192, 256, 320}` behavior whenever `cap <= 320`; unlocks the extended
/// 11-bucket `{64, 96, 128, 160, 192, 224, 256, 320, 384, 448, 512}` table clamped by `cap` when `cap > 320`.
inline std::vector<int> batch_shares_bucketed(const std::vector<std::vector<double>>& joint, int cap, int per_slot_cap,
                                              double p_min) {
    const size_t n = joint.size();
    if (n == 0) return {};
    if ((int) n > cap) return std::vector<int>(n, cap);
    const int max_r = std::max(1, std::min(per_slot_cap, cap));
    std::vector<int> rows(n, 1);
    int total = (int) n;
    // Step 1: Assign all positive-EV drafts above `p_min`, highest joint probability first, within `cap`.
    while (total < cap) {
        size_t best = n;
        double best_p = p_min;
        for (size_t i = 0; i < n; ++i) {
            if (rows[i] >= max_r) continue;
            const size_t k = (size_t) rows[i] - 1;
            if (k < joint[i].size() && joint[i][k] >= best_p &&
                (best == n || joint[i][k] > joint[best][(size_t) rows[best] - 1])) {
                best = i;
                best_p = joint[i][k];
            }
        }
        if (best == n) break;
        ++rows[best];
        ++total;
    }
    // Step 2: Quantize total rows to stable CUDA Graph buckets when n >= 8 and total > 64.
    if (n >= 8 && total > 64) {
        int lo_b = 64, hi_b = std::min(cap > 320 ? 512 : 320, cap);
        if (cap <= 320) {
            static constexpr int kBuckets[5] = {64, 128, 192, 256, 320};
            for (int b : kBuckets) {
                if (b <= total && b <= cap) lo_b = b;
                if (b >= total && b <= cap) { hi_b = b; break; }
            }
        } else {
            static constexpr int kBucketsExt[11] = {64, 96, 128, 160, 192, 224, 256, 320, 384, 448, 512};
            hi_b = cap;
            for (int b : kBucketsExt) {
                if (b > cap) break;
                if (b <= total) lo_b = b;
                if (b >= total) { hi_b = b; break; }
            }
        }
        if (total != lo_b && total != hi_b) {
            const int overshoot = total - lo_b;
            const int gap = hi_b - total;
            if (lo_b >= (int) n && overshoot <= 16) {
                // Trim the lowest-probability tail rows down to `lo_b` for exact graph hit.
                while (total > lo_b) {
                    size_t worst = n;
                    for (size_t i = 0; i < n; ++i)
                        if (rows[i] > 1 &&
                            (worst == n || joint[i][(size_t) rows[i] - 2] <= joint[worst][(size_t) rows[worst] - 2]))
                            worst = i;
                    if (worst == n) break;
                    --rows[worst];
                    --total;
                }
            } else if (hi_b <= cap && gap <= 32) {
                // Top up only with real positive-probability drafts (> 0.05) toward `hi_b` (never blind zero-prob rows).
                while (total < hi_b) {
                    size_t best = n;
                    double best_p = 0.05;
                    for (size_t i = 0; i < n; ++i) {
                        if (rows[i] >= max_r) continue;
                        const size_t k = (size_t) rows[i] - 1;
                        if (k < joint[i].size() && joint[i][k] >= best_p &&
                            (best == n || joint[i][k] > joint[best][(size_t) rows[best] - 1])) {
                            best = i;
                            best_p = joint[i][k];
                        }
                    }
                    if (best == n) break;
                    ++rows[best];
                    ++total;
                }
            }
        }
    }
    return rows;
}

/// The rows of a batch round for drafters that set their own windows' length (no chances to weigh): from the rows each window would take
/// alone (`want`, at least 1 each). With no more slots than rows one pass serves them all: windows that fit together keep their rows, else the
/// rows are shared max-min fairly (the windows wanting least are served in full, the others split what is left evenly, a
/// remainder row going to the window wanting less, then the earlier slot), so no slot is held to one row while another
/// takes the pass. With more slots than rows each may take the cap.
inline std::vector<int> batch_fair_shares(const std::vector<int>& want, int cap) {
    const size_t n = want.size();
    if (n == 0) return {};
    if ((int) n > cap) return std::vector<int>(n, cap);
    std::vector<size_t> ord(n);
    for (size_t i = 0; i < n; ++i) ord[i] = i;
    std::stable_sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return want[a] < want[b]; });
    std::vector<int> rows(n, 1);
    int left = cap;
    for (size_t k = 0; k < n; ++k) {
        const int rest = (int) (n - k);
        const int share = std::max(1, (left + rest - 1) / rest);
        rows[ord[k]] = std::max(1, std::min(want[ord[k]], share));
        left -= rows[ord[k]];
    }
    return rows;
}

/// The windows of `rows` packed into groups of at most `cap` rows and at most `max_segs` segments, first fit in slot
/// order: each group starts at the first window not yet taken and takes every later one that still fits. Any window
/// larger than `cap` runs alone in its own group rather than being dropped.
inline std::vector<std::vector<size_t>> batch_groups(const std::vector<int>& rows, int cap,
                                                     size_t max_segs = basalt::kernels::kWindowSegsMax) {
    std::vector<std::vector<size_t>> out;
    const size_t seg_cap = std::max<size_t>(1, max_segs);
    std::vector<bool> taken(rows.size(), false);
    for (size_t first = 0; first < rows.size(); ++first) {
        if (taken[first]) continue;
        std::vector<size_t> group;
        if (rows[first] > cap) {
            group.push_back(first);
            taken[first] = true;
            out.push_back(std::move(group));
            continue;
        }
        int n = 0;
        for (size_t i = first; i < rows.size() && group.size() < seg_cap; ++i)
            if (!taken[i] && n + rows[i] <= cap) {
                group.push_back(i);
                taken[i] = true;
                n += rows[i];
            }
        out.push_back(std::move(group));
    }
    return out;
}

}  // namespace basalt::program::serve
