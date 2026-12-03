#include "caldera_router/consistent_hash.hpp"
#include "caldera_router/json_extract.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <sstream>

namespace caldera::router {

ConsistentHashRouter::ConsistentHashRouter(double load_factor, size_t vnodes_per_backend)
    : load_factor_(load_factor >= 1.0 ? load_factor : 1.0),
      vnodes_per_backend_(vnodes_per_backend > 0 ? vnodes_per_backend : 128) {}

void ConsistentHashRouter::rebuild_ring_locked() {
    ring_.clear();
    size_t active_count = 0;
    for (const auto& b : backends_) {
        if (b.active) ++active_count;
    }
    ring_.reserve(active_count * vnodes_per_backend_);
    for (size_t idx = 0; idx < backends_.size(); ++idx) {
        if (!backends_[idx].active) continue;
        const std::string& id = backends_[idx].ep.id;
        for (size_t v = 0; v < vnodes_per_backend_; ++v) {
            std::string label;
            label.reserve(id.size() + 16);
            label.append(id);
            label.push_back('#');
            label.append(std::to_string(v));
            ring_.push_back(VNode{hash64(label), idx});
        }
    }
    std::sort(ring_.begin(), ring_.end(), [](const VNode& a, const VNode& b) {
        if (a.hash != b.hash) return a.hash < b.hash;
        return a.backend_idx < b.backend_idx;
    });
}

bool ConsistentHashRouter::add_backend(const BackendEndpoint& ep, bool initially_healthy) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& b : backends_) {
        if (b.ep.id == ep.id) {
            if (b.active) return false;
            // Re-activate gracefully removed backend
            b.ep = ep;
            b.active = true;
            b.healthy = initially_healthy;
            rebuild_ring_locked();
            return true;
        }
    }
    BackendState st{};
    st.token = next_token_++;
    st.ep = ep;
    st.active = true;
    st.healthy = initially_healthy;
    backends_.push_back(std::move(st));
    rebuild_ring_locked();
    return true;
}

bool ConsistentHashRouter::remove_backend(const std::string& id) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& b : backends_) {
        if (b.ep.id == id && b.active) {
            b.active = false;
            b.healthy = false;
            rebuild_ring_locked();
            return true;
        }
    }
    return false;
}

void ConsistentHashRouter::set_backend_health(const std::string& id, bool healthy, double rtt_ms) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& b : backends_) {
        if (b.ep.id == id && b.active) {
            b.healthy = healthy;
            if (rtt_ms >= 0.0) {
                b.last_health_rtt_ms = rtt_ms;
            }
            return;
        }
    }
}

std::optional<RouteChoice> ConsistentHashRouter::acquire(
    uint64_t routing_key,
    const std::unordered_set<std::string>* exclude_ids) {
    std::lock_guard<std::mutex> lk(mu_);

    if (ring_.empty()) {
        ++total_no_backend_errors_;
        return std::nullopt;
    }

    size_t eligible_count = 0;
    int64_t eligible_inflight = 0;
    for (const auto& b : backends_) {
        if (!b.active || !b.healthy) continue;
        if (exclude_ids && exclude_ids->count(b.ep.id) > 0) continue;
        ++eligible_count;
        eligible_inflight += b.in_flight;
    }

    if (eligible_count == 0) {
        ++total_no_backend_errors_;
        return std::nullopt;
    }

    // CH-BL bounded-load cap: ceil(load_factor * (total_inflight + 1) / N_healthy)
    const double mean_load = static_cast<double>(eligible_inflight + 1) / static_cast<double>(eligible_count);
    const int64_t cap = std::max<int64_t>(1, static_cast<int64_t>(std::ceil(load_factor_ * mean_load)));

    auto it = std::lower_bound(ring_.begin(), ring_.end(), routing_key,
        [](const VNode& v, uint64_t k) { return v.hash < k; });
    size_t start_pos = (it == ring_.end()) ? 0 : static_cast<size_t>(it - ring_.begin());

    constexpr size_t kNone = std::numeric_limits<size_t>::max();
    size_t primary_idx = kNone;
    size_t chosen_idx = kNone;
    std::vector<uint8_t> visited(backends_.size(), 0);
    size_t visited_eligible = 0;

    for (size_t step = 0; step < ring_.size() && visited_eligible < eligible_count; ++step) {
        const size_t pos = (start_pos + step) % ring_.size();
        const size_t bidx = ring_[pos].backend_idx;
        if (visited[bidx]) continue;
        visited[bidx] = 1;

        const auto& b = backends_[bidx];
        if (!b.active || !b.healthy) continue;
        if (exclude_ids && exclude_ids->count(b.ep.id) > 0) continue;
        ++visited_eligible;

        if (primary_idx == kNone) {
            primary_idx = bidx;
        }
        if (b.in_flight < cap) {
            chosen_idx = bidx;
            break;
        }
    }

    // Defensive fallback to least-loaded eligible backend (should not trigger under valid cap >= 1)
    if (chosen_idx == kNone) {
        int64_t min_load = std::numeric_limits<int64_t>::max();
        for (size_t idx = 0; idx < backends_.size(); ++idx) {
            const auto& b = backends_[idx];
            if (!b.active || !b.healthy) continue;
            if (exclude_ids && exclude_ids->count(b.ep.id) > 0) continue;
            if (b.in_flight < min_load) {
                min_load = b.in_flight;
                chosen_idx = idx;
            }
        }
    }

    if (chosen_idx == kNone) {
        ++total_no_backend_errors_;
        return std::nullopt;
    }

    const bool is_primary = (chosen_idx == primary_idx);
    auto& chosen = backends_[chosen_idx];
    ++chosen.in_flight;
    ++chosen.requests_total;
    ++total_in_flight_;
    ++total_routed_;

    if (is_primary) {
        ++chosen.primary_hits;
        ++total_primary_hits_;
    } else {
        ++chosen.spillovers_in;
        if (primary_idx != kNone) {
            ++backends_[primary_idx].spillovers_out;
        }
        ++total_spillovers_;
    }

    RouteChoice rc{};
    rc.backend_token = chosen.token;
    rc.endpoint = chosen.ep;
    rc.is_primary_hit = is_primary;
    rc.is_spillover = !is_primary;
    rc.cap_at_dispatch = cap;
    return rc;
}

void ConsistentHashRouter::release(uint64_t backend_token, uint64_t bytes_proxied, bool had_error) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& b : backends_) {
        if (b.token == backend_token) {
            if (b.in_flight > 0) --b.in_flight;
            if (total_in_flight_ > 0) --total_in_flight_;
            b.bytes_proxied += bytes_proxied;
            if (had_error) ++b.errors;
            return;
        }
    }
}

std::vector<BackendEndpoint> ConsistentHashRouter::list_backends() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<BackendEndpoint> out;
    out.reserve(backends_.size());
    for (const auto& b : backends_) {
        if (b.active) out.push_back(b.ep);
    }
    return out;
}

RouterMetricsSnapshot ConsistentHashRouter::snapshot() const {
    std::lock_guard<std::mutex> lk(mu_);
    RouterMetricsSnapshot s{};
    s.total_routed = total_routed_;
    s.primary_hits = total_primary_hits_;
    s.spillover_total = total_spillovers_;
    s.no_backend_errors = total_no_backend_errors_;
    s.total_in_flight = total_in_flight_;
    s.load_factor = load_factor_;
    s.vnodes_per_backend = vnodes_per_backend_;
    s.hit_rate = (total_routed_ > 0)
        ? (static_cast<double>(total_primary_hits_) / static_cast<double>(total_routed_))
        : 1.0;

    for (const auto& b : backends_) {
        if (!b.active) continue;
        ++s.total_backends;
        if (b.healthy) ++s.healthy_backends;
        BackendMetricsSnapshot bm{};
        bm.id = b.ep.id;
        bm.host = b.ep.host;
        bm.port = b.ep.port;
        bm.healthy = b.healthy;
        bm.in_flight = b.in_flight;
        bm.requests_total = b.requests_total;
        bm.primary_hits = b.primary_hits;
        bm.spillovers_in = b.spillovers_in;
        bm.spillovers_out = b.spillovers_out;
        bm.errors = b.errors;
        bm.bytes_proxied = b.bytes_proxied;
        bm.last_health_rtt_ms = b.last_health_rtt_ms;
        s.backends.push_back(std::move(bm));
    }
    return s;
}

std::string ConsistentHashRouter::metrics_json(double uptime_seconds) const {
    const auto s = snapshot();
    char num_buf[64];
    std::string out;
    out.reserve(512 + s.backends.size() * 256);
    out += "{\n";
    std::snprintf(num_buf, sizeof(num_buf), "%.3f", uptime_seconds);
    out += "  \"uptime_s\": "; out += num_buf; out += ",\n";
    out += "  \"healthy_backends\": " + std::to_string(s.healthy_backends) + ",\n";
    out += "  \"total_backends\": " + std::to_string(s.total_backends) + ",\n";
    std::snprintf(num_buf, sizeof(num_buf), "%.4f", s.load_factor);
    out += "  \"load_factor\": "; out += num_buf; out += ",\n";
    out += "  \"vnodes_per_backend\": " + std::to_string(s.vnodes_per_backend) + ",\n";
    out += "  \"total_in_flight\": " + std::to_string(s.total_in_flight) + ",\n";
    out += "  \"total_routed\": " + std::to_string(s.total_routed) + ",\n";
    out += "  \"primary_hits\": " + std::to_string(s.primary_hits) + ",\n";
    std::snprintf(num_buf, sizeof(num_buf), "%.6f", s.hit_rate);
    out += "  \"hit_rate\": "; out += num_buf; out += ",\n";
    out += "  \"spillover_total\": " + std::to_string(s.spillover_total) + ",\n";
    out += "  \"no_backend_errors\": " + std::to_string(s.no_backend_errors) + ",\n";
    out += "  \"backends\": [\n";
    for (size_t i = 0; i < s.backends.size(); ++i) {
        const auto& b = s.backends[i];
        out += "    {\n";
        out += "      \"id\": " + json_escape(b.id) + ",\n";
        out += "      \"host\": " + json_escape(b.host) + ",\n";
        out += "      \"port\": " + std::to_string(b.port) + ",\n";
        out += "      \"healthy\": "; out += (b.healthy ? "true" : "false"); out += ",\n";
        out += "      \"in_flight\": " + std::to_string(b.in_flight) + ",\n";
        out += "      \"requests_total\": " + std::to_string(b.requests_total) + ",\n";
        out += "      \"primary_hits\": " + std::to_string(b.primary_hits) + ",\n";
        out += "      \"spillovers_in\": " + std::to_string(b.spillovers_in) + ",\n";
        out += "      \"spillovers_out\": " + std::to_string(b.spillovers_out) + ",\n";
        out += "      \"errors\": " + std::to_string(b.errors) + ",\n";
        out += "      \"bytes_proxied\": " + std::to_string(b.bytes_proxied) + ",\n";
        std::snprintf(num_buf, sizeof(num_buf), "%.3f", b.last_health_rtt_ms);
        out += "      \"last_health_rtt_ms\": "; out += num_buf; out += "\n";
        out += "    }";
        if (i + 1 < s.backends.size()) out.push_back(',');
        out.push_back('\n');
    }
    out += "  ]\n";
    out += "}\n";
    return out;
}

std::optional<BackendEndpoint> parse_backend_spec(std::string_view spec) {
    if (spec.rfind("http://", 0) == 0) {
        spec.remove_prefix(7);
    }
    // Strip trailing slash/path if any
    if (const auto slash = spec.find('/'); slash != std::string_view::npos) {
        spec = spec.substr(0, slash);
    }
    const auto colon = spec.rfind(':');
    if (colon == std::string_view::npos || colon == 0 || colon + 1 >= spec.size()) {
        return std::nullopt;
    }
    std::string host(spec.substr(0, colon));
    std::string port_str(spec.substr(colon + 1));
    unsigned long port_val = 0;
    for (char c : port_str) {
        if (c < '0' || c > '9') return std::nullopt;
        port_val = port_val * 10 + static_cast<unsigned long>(c - '0');
        if (port_val > 65535) return std::nullopt;
    }
    if (port_val == 0) return std::nullopt;
    BackendEndpoint ep{};
    ep.host = host;
    ep.port = static_cast<uint16_t>(port_val);
    ep.id = host + ":" + std::to_string(ep.port);
    return ep;
}

} // namespace caldera::router
