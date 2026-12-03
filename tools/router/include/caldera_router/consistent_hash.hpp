#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

namespace caldera::router {

struct BackendEndpoint {
    std::string id;   // Unique identifier, e.g. "127.0.0.1:8081"
    std::string host;
    uint16_t port = 8080;
};

struct BackendMetricsSnapshot {
    std::string id;
    std::string host;
    uint16_t port = 0;
    bool healthy = true;
    int64_t in_flight = 0;
    uint64_t requests_total = 0;
    uint64_t primary_hits = 0;
    uint64_t spillovers_in = 0;
    uint64_t spillovers_out = 0;
    uint64_t errors = 0;
    uint64_t bytes_proxied = 0;
    double last_health_rtt_ms = 0.0;
};

struct RouterMetricsSnapshot {
    uint64_t total_routed = 0;
    uint64_t primary_hits = 0;
    uint64_t spillover_total = 0;
    uint64_t no_backend_errors = 0;
    int64_t total_in_flight = 0;
    size_t healthy_backends = 0;
    size_t total_backends = 0;
    double load_factor = 1.25;
    size_t vnodes_per_backend = 128;
    double hit_rate = 0.0;
    std::vector<BackendMetricsSnapshot> backends;
};

struct RouteChoice {
    uint64_t backend_token = 0; // Stable internal token for release/error accounting
    BackendEndpoint endpoint;
    bool is_primary_hit = false;
    bool is_spillover = false;
    int64_t cap_at_dispatch = 0;
};

/// Consistent Bounded-Load Hashing (CH-BL) router with virtual ring (default 128 vnodes/backend)
/// and bounded load cap = ceil(load_factor * (total_in_flight + 1) / healthy_backends).
class ConsistentHashRouter {
public:
    explicit ConsistentHashRouter(double load_factor = 1.25, size_t vnodes_per_backend = 128);

    /// Add or re-add a backend (rebuilds virtual ring). Returns false if already active with same id.
    bool add_backend(const BackendEndpoint& ep, bool initially_healthy = true);

    /// Gracefully remove a backend by id (in-flight requests still finish & release cleanly).
    bool remove_backend(const std::string& id);

    /// Update backend health status and last probe RTT.
    void set_backend_health(const std::string& id, bool healthy, double rtt_ms = -1.0);

    /// Acquire a backend lease for `routing_key` respecting CH-BL cap and optional exclusion list
    /// (used for seamless failover retry when a backend fails connect).
    std::optional<RouteChoice> acquire(
        uint64_t routing_key,
        const std::unordered_set<std::string>* exclude_ids = nullptr);

    /// Release an acquired backend lease and record proxied bytes / error state.
    void release(uint64_t backend_token, uint64_t bytes_proxied = 0, bool had_error = false);

    /// List all currently configured backends (for health probing).
    std::vector<BackendEndpoint> list_backends() const;

    /// Point-in-time telemetry snapshot.
    RouterMetricsSnapshot snapshot() const;

    /// Render telemetry snapshot as JSON.
    std::string metrics_json(double uptime_seconds) const;

private:
    struct BackendState {
        uint64_t token = 0;
        BackendEndpoint ep;
        bool active = true; // false if removed while still draining in-flight requests
        bool healthy = true;
        int64_t in_flight = 0;
        uint64_t requests_total = 0;
        uint64_t primary_hits = 0;
        uint64_t spillovers_in = 0;
        uint64_t spillovers_out = 0;
        uint64_t errors = 0;
        uint64_t bytes_proxied = 0;
        double last_health_rtt_ms = 0.0;
    };

    struct VNode {
        uint64_t hash = 0;
        size_t backend_idx = 0;
    };

    void rebuild_ring_locked();

    double load_factor_ = 1.25;
    size_t vnodes_per_backend_ = 128;

    mutable std::mutex mu_;
    uint64_t next_token_ = 1;
    std::vector<BackendState> backends_;
    std::vector<VNode> ring_;

    int64_t total_in_flight_ = 0;
    uint64_t total_routed_ = 0;
    uint64_t total_primary_hits_ = 0;
    uint64_t total_spillovers_ = 0;
    uint64_t total_no_backend_errors_ = 0;
};

/// Parse "host:port" string into BackendEndpoint.
std::optional<BackendEndpoint> parse_backend_spec(std::string_view spec);

} // namespace caldera::router
