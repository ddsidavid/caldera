#pragma once

#include "caldera_router/consistent_hash.hpp"

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>

namespace caldera::router {

struct HealthProbeConfig {
    std::string path = "/health";
    int interval_ms = 2000;
    int timeout_ms = 1000;
    int unhealthy_threshold = 2;
    int healthy_threshold = 1;
};

struct ProbeResult {
    bool ok = false;
    int status_code = 0;
    double rtt_ms = 0.0;
};

/// Perform a single non-blocking TCP HTTP GET health probe with strict timeout.
ProbeResult probe_backend_once(const BackendEndpoint& ep, const std::string& path, int timeout_ms);

/// Background active health prober updating ConsistentHashRouter backend health states.
class HealthProber {
public:
    HealthProber(ConsistentHashRouter& router, HealthProbeConfig cfg);
    ~HealthProber();

    HealthProber(const HealthProber&) = delete;
    HealthProber& operator=(const HealthProber&) = delete;

    void start();
    void stop();

    /// Run one synchronous sweep across all active backends immediately.
    void probe_all_now();

private:
    void run_loop();

    ConsistentHashRouter& router_;
    HealthProbeConfig cfg_;

    std::atomic<bool> running_{false};
    std::mutex cv_mu_;
    std::condition_variable cv_;
    std::thread thread_;

    struct Streak {
        int consecutive_ok = 0;
        int consecutive_fail = 0;
    };
    std::mutex streak_mu_;
    std::unordered_map<std::string, Streak> streaks_;
};

} // namespace caldera::router
