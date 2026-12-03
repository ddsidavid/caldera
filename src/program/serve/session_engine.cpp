// src/program/serve/session_engine.cpp - the shared server over a model's ModelSession: one token per window.
#include "basalt/core/gpu_mem_info.hpp"
#include "session_engine.hpp"

#include "batch_plan.hpp"
#include "prompt_window.hpp"
#include "decode_loop.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/program/community_row.hpp"
#include "basalt/program/conv_cache.hpp"
#include "basalt/program/probe_rates.hpp"
#include "basalt/protocol.hpp"
#include "basalt/spec/draft_policy.hpp"
#include "basalt/vision/ffmpeg_api.hpp"
#include "basalt/vision/video.hpp"

#include <algorithm>
#include <iterator>
#include <limits>
#include <sstream>
#include <unordered_map>

namespace basalt::program::serve {

namespace {

constexpr int32_t kEmbeddingsMagic = 0x31455653;

bool async_ckpt_ring_enabled() {
    static const bool on = [] {
        const char* s = std::getenv("BASALT_PATHB_ASYNC_CKPT_RING");
        return s && std::strcmp(s, "1") == 0;
    }();
    return on;
}

bool solo_dflash_grammar_enabled() {
    static const bool on = [] {
        const char* s = std::getenv("BASALT_PATHB_DFLASH_GRAMMAR");
        return s && std::strcmp(s, "1") == 0;
    }();
    return on;
}

class SessionRuntime;

/// A picture's (or a video group's) embedding rows, placed at prompt position `at`, and its grid.
struct Block {
    int64_t at = 0;
    std::vector<float> rows;
    int n_rows = 0;
    basalt::model::ImageGrid grid;
};

class SessionRuntime final : public Runtime {
public:
    SessionRuntime(CommonOptions& options, basalt::core::ModelFile& file, std::string& error, basalt::model::Started& started)
        : Runtime(options, file, error, started.model->desc().n_vocab, vocab_), model_(*started.model),
          sessions_(std::move(started.sessions)) {}
    ~SessionRuntime() override {
        drain_root_readers_host();
        if (ckpt_copy_st_) {
            (void) cudaStreamSynchronize(ckpt_copy_st_);
            cudaStreamDestroy(ckpt_copy_st_);
            ckpt_copy_st_ = nullptr;
        }
        if (root_state_upload_ev_) {
            cudaEventDestroy(root_state_upload_ev_);
            root_state_upload_ev_ = nullptr;
        }
        for (CkptRingSlot& slot : ckpt_ring_) {
            if (slot.h2d_done) {
                cudaEventDestroy(slot.h2d_done);
                slot.h2d_done = nullptr;
            }
            if (slot.host_pinned) {
                cudaFreeHost(slot.host_pinned);
                slot.host_pinned = nullptr;
                slot.host_cap = 0;
            }
            slot.in_flight = false;
            slot.held_ref.clear();
        }
        root_state_pin_.clear();
        root_state_src_ = nullptr;
        for (cudaEvent_t& ev : slot_evs_) {
            if (ev) {
                cudaEventDestroy(ev);
                ev = nullptr;
            }
        }
        slot_evs_.clear();
        root_readers_.clear();
        if (root_state_dev_) {
            cudaFree(root_state_dev_);
            root_state_dev_ = nullptr;
            root_state_cap_ = 0;
        }
        if (root_state_pinned_) {
            cudaFreeHost(root_state_pinned_);
            root_state_pinned_ = nullptr;
            root_state_pinned_cap_ = 0;
        }
        if (root_state_ev_) {
            cudaEventDestroy(root_state_ev_);
            root_state_ev_ = nullptr;
        }
    }

    int init_before_input() override {
        if (sessions_.size() != (size_t) std::max(o.batch, 1)) {   // the start makes one per slot
            basalt::log::error("basalt serve", "the model has %zu sessions for %d slots", sessions_.size(), std::max(o.batch, 1));
            return 1;
        }
        // one policy for the solo windows and one for the batch windows, whose rounds cost differently
        policy.emplace(session().max_window());
        bpolicy.emplace(session().max_window());
        if (lookup_on()) sfx.emplace(std::max(1, o.suffix_draft), 64, (size_t) o.max_context + 4096);
        if (o.batch > 0) {
            bs.resize((size_t) o.batch);
            slot_sampling.resize((size_t) o.batch);
        }
        conversations.emplace((size_t) o.conversation_cache_mib << 20, (size_t) o.conversation_cache_slots);
        if (o.conversation_cache_disk_mib > 0) {
            const auto t0 = Clock::now();
            std::string text = "basalt conversation state " + model_.desc().arch + " vision_in_engine " + (o.vision_in_engine ? "1" : "0");
            if (const std::string rope = basalt::model::rope_flag_words(o.rope); !rope.empty()) text += " " + rope;
            const uint64_t identity = basalt::core::conversation_store_hash_file(
                o.model, basalt::core::conversation_store_hash(text.data(), text.size(), 1));
            std::string de;
            disk.set_row_cells(session().disk_row_cells());
            if (o.prompt_cache <= 0) {
                basalt::log::warn("basalt serve", "conversation cache on disk off: --prompt-cache 0");
            } else if (!disk.open(o.conversation_cache_dir, identity, (uint64_t) o.conversation_cache_disk_mib << 20, de)) {
                basalt::log::warn("basalt serve", "conversation cache on disk off: %s", de.c_str());
            } else {
                conversations->set_spill(true);
                const auto st = disk.stats();
                basalt::log::info("basalt serve", "conversation cache on disk: %s, %zu conversations of this model "
                                  "(%.2f GiB), budget %lld MiB, indexed in %.0f ms", o.conversation_cache_dir.c_str(),
                                  st.files, (double) st.bytes / 1073741824.0, (long long) o.conversation_cache_disk_mib,
                                  std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
            }
        }
        if (o.grammar) {   // the token texts the grammar walks, read from the pack's tokenizer files
            std::vector<uint8_t> vj, tj;
            std::string gerr;
            basalt::program::grammar::PackVocab pv;
            std::vector<int32_t> ends(o.eos_ids.begin(), o.eos_ids.end());
            if (!basalt::core::read_range(model_file.range("tokenizer/vocab.json"), vj, gerr) ||
                !basalt::core::read_range(model_file.range("tokenizer/token_type.json"), tj, gerr) ||
                !basalt::program::grammar::vocab_from_pack(std::string_view((const char*) vj.data(), vj.size()),
                                                           std::string_view((const char*) tj.data(), tj.size()),
                                                           (size_t) n_vocab, ends, pv, gerr)) {
                basalt::log::error("basalt serve", "--grammar on: %s", gerr.c_str());
                return 2;
            }
            vocab_ = std::move(pv);
        }
        return 0;
    }
    // the pack's quantization label and the PCI bus ids of the cards this engine computes on, primary first: what a
    // benchmark row records
    std::string identity_words() const {
        const basalt::core::Json* nm = model_file.meta().get("name");
        std::string ids;
        for (const basalt::model::GpuCards::Card& c : o.gpus.cards) {
            const int d = c.device;
            std::string bus;
            if (basalt::core::device_pci_bus_id(d, bus)) ids += (ids.empty() ? "" : ",") + bus;
        }
        std::string quant = basalt::program::pack_quant_label(nm != nullptr && nm->is_string() ? nm->s : std::string());
        if (quant == "unknown" && !o.community_quant.empty()) quant = o.community_quant;   // the model names it when the pack's name does not
        return "quant=" + quant + " gpus=" + ids + " ";
    }
    int init_after_input() override {
        if (!reserve_checkpoints()) return 1;
        for (auto& s : sessions_)
            if (const basalt::model::Result r = s->prepare(); !r.ok()) {
                basalt::log::error("basalt serve", "%s", r.message.c_str());
                return 1;
            }
        start_guard();
        // whether the in-engine encoder reads video: FFmpeg found, for a model that reads the shared patches
        if (o.vision_in_engine && sessions_[0]->reads_patches()) std::printf("%s\n", basalt::vision::video_line().c_str());
        std::printf("INFO %s\n", (identity_words() + sessions_[0]->info_words()).c_str());
        kv_ceiling_note();
        std::printf("READY %lld stop\n", (long long) o.max_context);
        std::fflush(stdout);
        return 0;
    }
    void print_info() override {
        const std::string slots = o.batch > 0 ? " batch_slots=" + std::to_string(o.batch) + " slot_cache=" +
                                                    std::to_string(o.prompt_cache > 0 ? 1 : 0) + " slot0_solo=1 solo_any_slot=1"
                                              : std::string();
        std::printf("INFO logit_bias=%lld context=%lld spec=%d mtp_max=0 lookup=0%s engine=" BASALT_VERSION "\n",
                    (long long) n_vocab, (long long) o.max_context, o.spec, slots.c_str());
    }
    bool prompt_window_ready() {
        if (halted() || !batch_on()) return false;
#ifdef BASALT_WITH_HTTP_CPP
        if (http_bridge_) {
            for (const BSlot& sl : bs) {
                if (sl.active) return true;
            }
            return false;
        }
#endif
        std::lock_guard<std::mutex> lk(in_mu);
        while (!in_lines.empty() && in_lines.front().rfind("BYIELD ", 0) == 0) in_lines.pop_front();
        return prompt_window_queue(in_lines, bs);
    }
    bool next_batch_window() override;
    bool slot_ready(int b) override { return (size_t) b >= pool_ready_.size() || pool_ready_[(size_t) b]; }
    basalt::model::ModelSession& slot_session(int b) override { return *sessions_[(size_t) b]; }
    void probe_command(const std::string& line, std::string& e) override {
        basalt::program::ProbeEnv env;
        if (const basalt::model::Result r = session().probe_env(env); !r.ok()) { e = "PROBE: " + r.message; return; }
        if (line.rfind("PROBE set ", 0) == 0) {   // PROBE set workers=K: a live value for the next requests
            std::istringstream kvs(line.substr(10));
            for (std::string kv; kvs >> kv;) {
                const int v = kv.rfind("workers=", 0) == 0 ? std::atoi(kv.c_str() + 8) : -1;
                if (v >= 1) env.pool->set_active_workers(v);
                else e = "PROBE: bad setting " + kv;
            }
            if (e.empty()) std::printf("PROBE end workers=%d\n", env.pool->active_workers());
        } else if (line == "PROBE rates") {
            basalt::program::probe_rates(env, stdout, e);
        } else {
            e = "PROBE: expected PROBE rates or PROBE set";
        }
    }
    // VRAM <mib>: the session leaves that much free from now on; VRAM alone: the start's reserve.  One reply line.
    bool vram_command(const std::string& cmd, std::string& e, bool, std::string* reply) override {
        char* end = nullptr;
        const long long reserve = cmd.size() > 4 ? std::strtoll(cmd.c_str() + 4, &end, 10) : -1;
        if (cmd.size() > 4 && (end == cmd.c_str() + 4 || reserve < 0)) { e = "expected: VRAM [reserve_mib]"; return false; }
        if (reserve >= 0) {
            const int floor = vram_floor_mib();
            if (reserve < floor) {
                e = "VRAM reserve is below " + std::to_string(floor) + " MiB";
                return false;
            }
            if ((uint64_t) reserve > (UINT64_MAX >> 20)) {
                e = "VRAM reserve is too large";
                return false;
            }
        }
        int64_t slots = 0;
        if (const basalt::model::Result r = session().set_vram_reserve(reserve, slots); !r.ok()) {
            e = r.message;
            return false;
        }
        return memory_reply(reserve, slots, reply);
    }
    void sleep_command(bool down, std::string& e) override {
        std::string reply;
        int64_t slots = -1;
        if (const basalt::model::Result r = session().set_low_memory(down, slots); !r.ok()) {
            e = r.message;
            return;
        }
        memory_reply(-1, slots, &reply);
        std::fputs(reply.c_str(), stdout);
    }
    void between_requests(const std::string&) override {}
    Flow run_request() override;
    void enc_command(const std::string& cmd) override;
    // The conversations the engine holds go to the disk tier when no stored copy reaches them: the RAM tier's at exit,
    // the solo session's and every idle slot's.
    int64_t disk_min_tokens() const override { return sessions_[0]->disk_min_tokens(); }
    size_t spill_to_disk(bool at_exit, size_t limit) override {
        drain_ckpt_ring();
        ckd_finish();   // a turn checkpoint's state may still be on its way to the host
        size_t written = 0;
        if (at_exit)
            while (conversations->size() > 0) {
                basalt::core::SavedConversation s = conversations->take(conversations->size() - 1);
                if (!disk_has(s.live.ids, s.live.imgs, s.checkpoints, s.cvec) && disk.put(std::move(s), kDiskQueueCap)) ++written;
            }
        const uint64_t floor = std::max<uint64_t>((uint64_t) o.conversation_cache_min_free_mib << 20, disk_floor);
        const auto spill = [&](const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs, const std::vector<ConvCheckpoint>& cks, bool cvec) {
            if (at_exit) disk.flush();   // one image in RAM at a time
            const int64_t positions = (int64_t) ids.size();
            if (!disk.fits(session().running_bytes() + session().cells_bytes(positions))) return;   // no copy the writer drops
            const uint64_t snapshot = session().running_bytes() + session().cells_bytes(positions);
            if (!admit_parking(snapshot, floor, "disk write", ids.size(), snapshot)) return;
            basalt::core::SavedConversation image;
            std::string se;
            if (!capture(image, ids, imgs, cks, cvec, se)) {
                basalt::log::warn("basalt serve", "conversation cache: not written to disk (%s)", se.c_str());
                return;
            }
            if (disk.put(std::move(image), kDiskQueueCap)) ++written;
        };
        const int active = active_;
        const bool slot0_cached = o.batch > 0 && !bs.empty() && bs[0].cached;
        if (live_ok && !live.empty() && !slot0_cached && !disk_has(live, live_imgs, checks, cvec_cached)) {
            set_active(0);
            spill(live, live_imgs, checks, cvec_cached);
        }
        for (int b = 0; b < (int) bs.size() && written < limit; ++b) {
            BSlot& sl = bs[(size_t) b];
            if (!sl.cached || sl.active || sl.partial || disk_has(sl.ids, sl.imgs, sl.checks, sl.cvec)) continue;
            set_active(b);
            spill(sl.ids, sl.imgs, sl.checks, sl.cvec);
        }
        set_active(active);
        if (at_exit) disk.flush();
        return written;
    }

    // Idle sessions holding elastic KV past their start base, oldest-idle first (batch slot >= 0, or -1 for solo).
    std::vector<std::pair<double, int>> idle_slots(int exclude_session, bool any) const {
        std::vector<std::pair<double, int>> idle;
        const double now = busy_now();
        auto holds = [&](int idx, double since) {
            return idx != exclude_session && (any || now - since >= kParkAfterBusy) &&
                   !sessions_[(size_t) idx]->kv_pinned() &&
                   sessions_[(size_t) idx]->kv_above_base();
        };
        const bool solo = solo_out != nullptr ? solo_out->live_ok && !solo_out->live.empty()
                                              : !solo_busy && live_ok && !live.empty();
        for (int b = 0; b < (int) bs.size(); ++b) {
            const BSlot& sl = bs[(size_t) b];
            if (b == 0 && slot0_solo() && !sl.cached && (solo || solo_busy)) continue;
            if (!sl.active && !sl.partial && b != park_keep && holds(b, sl.idle_busy))
                idle.emplace_back(sl.idle_busy, b);
        }
        if (solo && !(slot0_solo() && !bs.empty() && (bs[0].cached || bs[0].active || park_keep == 0)) &&
            holds(0, solo_idle_busy))
            idle.emplace_back(solo_idle_busy, -1);
        std::sort(idle.begin(), idle.end());
        return idle;
    }

    // Move an idle elastic-KV session's conversation out of VRAM (to RAM, or disk if already stored) and trim its KV to base.
    bool park_idle_slot(int b) {
        drain_ckpt_ring();
        ckd_finish();
        const int idx = b >= 0 ? b : 0;
        const int prev_active = active_;
        struct RestoreActive {
            SessionRuntime* rt;
            int prev;
            ~RestoreActive() { rt->set_active(prev); }
        } guard{this, prev_active};
        set_active(idx);

        std::vector<int32_t>& ids = b >= 0 ? bs[(size_t) b].ids : solo_out != nullptr ? solo_out->live : live;
        std::vector<ImgKey>& imgs = b >= 0 ? bs[(size_t) b].imgs : solo_out != nullptr ? solo_out->live_imgs : live_imgs;
        std::vector<ConvCheckpoint>& cks = b >= 0 ? bs[(size_t) b].checks : solo_out != nullptr ? solo_out->checks : checks;
        const bool cvec = b >= 0 ? bs[(size_t) b].cvec : solo_out != nullptr ? solo_out->cvec : cvec_cached;
        const std::string who = b >= 0 ? "slot " + std::to_string(b) : std::string("the solo session");
        const auto t0 = Clock::now();

        const bool has_conv = b >= 0 ? (bs[(size_t) b].cached && !ids.empty()) : !ids.empty();
        const int64_t positions = has_conv ? (int64_t) ids.size() : 0;
        const size_t cell_est = has_conv ? (session().running_bytes() + session().cells_bytes(positions) +
                                ids.size() * sizeof(int32_t) + imgs.size() * sizeof(ImgKey)) : 0;
        const uint64_t floor = std::max({(uint64_t) o.conversation_cache_min_free_mib << 20,
                                         disk.enabled() ? disk_floor : 0, basalt::platform::ram_reserve()});
        const bool keep = has_conv && (o.conversation_cache_min_tokens <= 0 || positions >= o.conversation_cache_min_tokens);
        const bool to_ram = keep && conversations->enabled() && capture_admit(cell_est, floor);
        const bool on_disk = keep && !to_ram && disk.enabled() && positions >= disk_min_tokens() &&
                             disk_has(ids, imgs, cks, cvec);
        if (!to_ram && !on_disk && keep) {
            double& noted = b >= 0 ? bs[(size_t) b].park_noted : solo_park_noted;
            const double since = b >= 0 ? bs[(size_t) b].idle_busy : solo_idle_busy;
            if (noted != since)
                basalt::log::info("basalt serve", "%s's idle conversation stays in VRAM: %zu MiB do not fit in RAM above "
                                  "the %llu MiB floor", who.c_str(), cell_est >> 20, (unsigned long long) (floor >> 20));
            noted = since;
            return false;
        }

        size_t bytes = 0;
        if (to_ram) {
            try {
                basalt::core::SavedConversation image;
                const std::vector<ConvCheckpoint> none;
                std::string se;
                if (!capture(image, ids, imgs, none, cvec, se)) {
                    basalt::log::warn("basalt serve", "%s's idle conversation stays in VRAM (%s)", who.c_str(), se.c_str());
                    return false;
                }
                if (!basalt::core::conversation_memory_admit(basalt::core::conversation_available_memory(), 0, floor)) {
                    basalt::log::info("basalt serve", "%s's idle conversation stays in VRAM: RAM below the %llu MiB floor "
                                      "after its capture", who.c_str(), (unsigned long long) (floor >> 20));
                    return false;
                }
                image.checkpoints = std::move(cks);
                bytes = image.bytes();
                conversations->put_slot(std::move(image), std::max<size_t>(bs.size(), 1));
                for (auto& sc : conversations->take_spilled())
                    if (!disk_has(sc.live.ids, sc.live.imgs, sc.checkpoints, sc.cvec)) disk.put(std::move(sc), kDiskQueueCap);
            } catch (const std::bad_alloc&) {
                basalt::log::warn("basalt serve", "%s's idle conversation stays in VRAM: allocation failed", who.c_str());
                return false;
            }
        }

        if (b >= 0) bs[(size_t) b].cached = false;
        else if (solo_out != nullptr) solo_out->live_ok = false;
        else live_ok = false;
        ids.clear();
        imgs.clear();
        cks.clear();

        const int64_t freed = session().trim_kv(0);
        char where[64];
        if (!has_conv) std::snprintf(where, sizeof where, "uncached");
        else if (to_ram) std::snprintf(where, sizeof where, "to RAM (%.0f MiB)", (double) bytes / 1048576.0);
        else if (on_disk) std::snprintf(where, sizeof where, "kept on disk only");
        else std::snprintf(where, sizeof where, "dropped, below the %d token minimum", o.conversation_cache_min_tokens);
        basalt::log::info("basalt serve", "%s's idle conversation, %lld tokens, %s in %.0f ms: %lld KV cells back",
                          who.c_str(), (long long) positions, where,
                          std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), (long long) freed);
        return freed > 0;
    }

    void park_idle_for(int exclude_session, int64_t kv_need) {
        if (kv_need <= 0) return;
        while (true) {
            const int64_t ceil = sessions_[(size_t) exclude_session]->kv_ceiling();
            if (ceil < 0 || kv_need <= ceil) break;
            const auto cand = idle_slots(exclude_session, /*any=*/true);
            bool parked = false;
            for (const auto& it : cand) {
                if (park_idle_slot(it.second)) {
                    kv_ceiling_note();
                    parked = true;
                    break;
                }
            }
            if (!parked) break;
        }
    }

    bool park_idle_engine(std::string&) override {
        const auto cand = idle_slots(-1, /*any=*/false);
        if (cand.empty()) return false;
        const auto slots_now = [&]() -> int64_t {
            const auto cards = sessions_[0]->experts_by_card();
            return cards.empty() ? -1 : cards[0].slots;
        };
        const int64_t before = slots_now();
        for (const auto& it : cand) {
            if (park_idle_slot(it.second)) {
                const int64_t after = slots_now();
                if (before >= 0 && after >= 0)
                    basalt::log::info("basalt serve", "idle: the expert cache %lld -> %lld slots",
                                      (long long) before, (long long) after);
                kv_ceiling_note();
                return true;
            }
        }
        return false;
    }
    // a model with an elastic KV: its ceiling as an INFO line whenever it moves (the server reports it in /v1/status)
    int64_t kv_ceiling_sent_ = -1;
    void kv_ceiling_note() override {
        const int64_t n = sessions_[0]->kv_ceiling();
        if (n < 0 || n == kv_ceiling_sent_) return;
        kv_ceiling_sent_ = n;
        std::printf("INFO elastic_kv_ceiling=%lld\n", (long long) n);
        std::fflush(stdout);
    }
    LookupCounts lookup_counts() override {
        const basalt::model::ModelSession::ExpertCounts c = sessions_[0]->expert_counts();
        return {c.hits, c.lookups, c.offloaded, c.files};
    }
    bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override {
        return sessions_[0]->expert_map(total, homes, routed);
    }
    std::vector<CardFacts> card_facts() override {
        std::vector<CardFacts> out;
        for (const basalt::model::ModelSession::CardExperts& c : sessions_[0]->experts_by_card())
            out.push_back({c.device, c.slots, 0.0, c.bytes, out.empty() ? -1 : 0});
        // every session's KV is on the main card; a second card holds experts only
        int64_t kv = 0;
        for (const auto& s : sessions_) kv = kv < 0 || s->kv_bytes() < 0 ? -1 : kv + s->kv_bytes();
        if (!out.empty()) out[0].kv_bytes = kv;
        return out;
    }
    /// The session's conversation as an image: its running state and its positional state by layer.
    bool capture(basalt::core::SavedConversation& image, const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs,
                 const std::vector<ConvCheckpoint>& cks, bool cvec, std::string& e) {
        const int64_t positions = (int64_t) ids.size();
        image.live.ids = ids;
        image.live.imgs = imgs;
        basalt::model::Result r = save_running_now(image.live.state_a, positions);
        if (r.ok()) r = session().save_cells(image.kv, positions);
        if (!r.ok()) { e = r.message; return false; }
        image.checkpoints = cks;
        image.cvec = cvec;
        return true;
    }
    // The outgoing conversation leaves the session for the RAM tier, or the disk tier when there is no RAM tier or
    // no room in it.
    bool park_current(size_t held, int64_t kept) override {
        drain_ckpt_ring();
        ckd_finish();   // a turn checkpoint's state may still be on its way to the host
        if ((!conversations->enabled() && !disk.enabled()) || !live_ok || live.empty()) return true;
        static const bool skip_park_shared = [] {
            const char* s = std::getenv("BASALT_PATHB_SKIP_PARK_SHARED");
            return s && std::strcmp(s, "1") == 0;
        }();
        if (skip_park_shared && o.batch > 0 && slots_share_cells()) {
            int64_t deepest_ck = 0;
            for (const ConvCheckpoint& c : checks) deepest_ck = std::max<int64_t>(deepest_ck, (int64_t) c.ids.size());
            if (kept > 0 || (deepest_ck > 0 && (int64_t) live.size() - deepest_ck <= 4096)) return true;
        }
        if (o.conversation_cache_min_tokens > 0 && (int64_t) live.size() < o.conversation_cache_min_tokens) return true;
        int64_t deepest = 0;
        for (const ConvCheckpoint& c : checks) deepest = std::max<int64_t>(deepest, (int64_t) c.ids.size());
        const bool disk_wants = disk.enabled() && !(kept > 0 && kept >= deepest) && !disk_has(live, live_imgs, checks, cvec_cached);
        bool to_disk = !conversations->enabled();
        if (to_disk && !disk_wants) return true;
        if (!to_disk)
            if (const size_t dropped = conversations->drop_superseded(live, live_imgs, checks, cvec_cached))
                basalt::log::info("basalt serve", "conversation cache: dropped %zu superseded cop%s of this "
                                  "conversation; parked=%zu", dropped, dropped == 1 ? "y" : "ies", conversations->size());
        const int64_t positions = (int64_t) live.size();
        size_t estimate = session().running_bytes() + session().cells_bytes(positions) +
                          live.size() * sizeof(int32_t) + live_imgs.size() * sizeof(ImgKey);
        for (const ConvCheckpoint& c : checks) estimate += c.bytes();
        const bool ram_room = !to_disk && conversations->make_room(estimate, held);
        if (!to_disk && !ram_room && disk_wants) to_disk = true;
        if (to_disk && !disk.fits(estimate)) return true;   // a full disk: no copy off the card that the writer drops
        if (to_disk ? disk.queued_bytes() + estimate > kDiskQueueCap : !ram_room) return true;
        const uint64_t floor = std::max<uint64_t>((uint64_t) o.conversation_cache_min_free_mib << 20, disk.enabled() ? disk_floor : 0);
        if (!admit_parking(estimate, floor, "parking", live.size(), estimate)) return true;
        basalt::core::SavedConversation image;
        if (!capture(image, live, live_imgs, checks, cvec_cached, err)) return false;
        (void) (to_disk ? disk.put(std::move(image), kDiskQueueCap) : conversations->put(std::move(image), held));
        report_conversations();
        for (auto& s : conversations->take_spilled())
            if (!disk_has(s.live.ids, s.live.imgs, s.checkpoints, s.cvec)) disk.put(std::move(s), kDiskQueueCap);
        return true;
    }
    bool copy_from_slot(int b, const ConvCheckpoint* at, std::string& e) override {
        if (!slots_share_cells()) { e = "this model's slots copy no cells"; return false; }
        if (b < 0 || b >= (int) sessions_.size()) { e = "source slot out of range"; return false; }
        if (b == active_) return true;
        ckd_finish();
        const int64_t upto = at != nullptr ? (int64_t) at->ids.size() : (int64_t) bs[(size_t) b].ids.size();
        if (upto <= 0) return true;
        if (const basalt::model::Result r = session().copy_cells_from(*sessions_[(size_t) b], upto); !r.ok()) {
            e = r.message;
            return false;
        }
        if (at != nullptr) {
            if (const basalt::model::Result r = restore_running_from(at->state_a, upto, /*allow_direct_pinned=*/slot_held.b != b); !r.ok()) {
                e = r.message;
                return false;
            }
            if (const basalt::model::Result r = session().set_history(at->ids.data(), upto); !r.ok()) {
                e = r.message;
                return false;
            }
            return true;
        }
        const int dst = active_;
        if (const basalt::model::Result rr = copy_running_d2d(b, dst, upto); !rr.ok()) {
            e = rr.message;
            return false;
        }
        if (const basalt::model::Result hr = session().set_history(bs[(size_t) b].ids.data(), upto); !hr.ok()) {
            e = hr.message;
            return false;
        }
        return true;
    }
    // slot 0 is the solo session, the only way a request reaches this with its state elsewhere
    bool copy_to_slot(int b, const std::vector<int32_t>& ids, std::string& e) override {
        if (b == active_) return true;
        if (!slots_share_cells()) { e = "this model's slots copy no cells"; return false; }
        if (b < 0 || b >= (int) sessions_.size()) { e = "destination slot out of range"; return false; }
        ckd_finish();
        const int64_t upto = (int64_t) ids.size();
        if (upto <= 0) return true;
        const int src = active_;
        set_active(b);
        const basalt::model::Result cr = session().copy_cells_from(*sessions_[(size_t) src], upto);
        const basalt::model::Result rr = cr.ok() ? copy_running_d2d(src, b, upto) : cr;
        const basalt::model::Result hr = rr.ok() ? session().set_history(ids.data(), upto) : rr;
        set_active(src);
        if (!hr.ok()) { e = hr.message; return false; }
        return true;
    }
    basalt::model::Result copy_running_d2d(int src_slot, int dst_slot, int64_t pos) {
        basalt::core::RunningState rs_src, rs_dst;
        if (const auto r = sessions_[(size_t) src_slot]->running_state(pos, true, rs_src); !r.ok()) return r;
        if (const auto r = sessions_[(size_t) dst_slot]->running_state(pos, false, rs_dst); !r.ok()) return r;
        if (rs_src.peer_regions.empty() && rs_dst.peer_regions.empty() &&
            rs_src.regions.size() == rs_dst.regions.size() && rs_src.head.size() == rs_dst.head.size()) {
            cudaStream_t st_src = static_cast<cudaStream_t>(rs_src.stream);
            cudaStream_t st_dst = static_cast<cudaStream_t>(rs_dst.stream);
            if (st_src != st_dst) cudaStreamSynchronize(st_src);
            bool ok = true;
            for (size_t i = 0; i < rs_src.regions.size(); ++i) {
                if (rs_src.regions[i].bytes != rs_dst.regions[i].bytes ||
                    cudaMemcpyAsync(rs_dst.regions[i].dev, rs_src.regions[i].dev, rs_src.regions[i].bytes,
                                    cudaMemcpyDeviceToDevice, st_dst) != cudaSuccess) {
                    ok = false; break;
                }
            }
            if (ok && cudaStreamSynchronize(st_dst) == cudaSuccess) {
                return sessions_[(size_t) dst_slot]->running_restored(pos, rs_src.head.data());
            }
        }
        // Fallback through host buffer (e.g. multi-card peer_regions)
        const int prev = active_;
        basalt::core::CheckpointBytes tmp;
        set_active(src_slot);
        const auto sr = save_running_now(tmp, pos);
        set_active(dst_slot);
        const auto rr = sr.ok() ? restore_running_from(tmp, pos) : sr;
        set_active(prev);
        return rr;
    }
    bool slots_share_cells() const override { return !sessions_.empty() && sessions_[0]->supports_slot_copy(); }
    int64_t slot_context(int) const override { return o.max_context; }
    bool slot0_solo() const override { return o.batch > 0; }

    /// The running state at `to`, kept in the chain; the oldest goes first past --prompt-cache.
    bool checkpoint_at(int64_t to, ConvCheckpoint::Source source, const std::vector<int64_t>& prompt) {
        // a session with no running state (running_bytes() == 0, adapter.hpp) has nothing to checkpoint;
        // skip it the way reserve_checkpoints() already does, instead of failing the request with the
        // adapter's "this model keeps no checkpoint"
        if (o.prompt_cache <= 0 || to < 1 || session().running_bytes() == 0) return true;
        drain_ckpt_ring();
        ckd_finish();   // the save before this one lands first; one that failed has left the chain
        if (touch_check(to, source)) return true;
        const std::vector<int32_t> ids(prompt.begin(), prompt.begin() + to);
        ConvCheckpoint c;
        if (!capture_check(session(), to, source, ids.data(), imgs_below(req_imgs, to), c)) return false;
        keep_check(std::move(c));
        return true;
    }

    /// The running state as it is now, into `to`: when this returns it has landed.
    basalt::model::Result save_running_now(basalt::core::CheckpointBytes& to, int64_t pos) {
        basalt::core::RunningState rs;
        if (const basalt::model::Result r = session().running_state(pos, true, rs); !r.ok()) return r;
        to.resize(rs.bytes());
        std::memcpy(to.data(), rs.head.data(), rs.head.size());
        std::string e;
        if (!basalt::core::running_copy_out(rs, to.data(), e)) return {basalt::model::Status::Error, e};
        return {};
    }
    /// A checkpoint's or a parked conversation's running state back into the session.
    /// In --batch mode, caches the most recently restored single-GPU payload (>=1 MiB) in device memory so slots 2..63
    /// sharing the same root checkpoint restore via D2D (~0.1 ms) instead of repeated 145 MiB PCIe H2D (~68 ms each).
    /// Wave 1B (BASALT_PATHB_ASYNC_CKPT_RING=1): Uses a 4-slot pinned async staging ring + dedicated non-blocking
    /// transfer stream + per-slot reader events (zero cudaStreamSynchronize, zero memcpy for pinned checkpoints).
    basalt::model::Result restore_running_from(const basalt::core::CheckpointBytes& from, int64_t pos,
                                               bool allow_direct_pinned = false) {
        basalt::core::RunningState rs;
        if (const basalt::model::Result r = session().running_state(pos, false, rs); !r.ok()) return r;
        if (from.size() != rs.bytes()) return {basalt::model::Status::Error, "a checkpoint's running state has the wrong size"};
        const size_t head_b = rs.head.size();
        const size_t payload_b = from.size() > head_b ? from.size() - head_b : 0;
        if (o.batch > 0 && rs.peer_regions.empty() && payload_b >= (1ull << 20)) {
            const uint8_t* p = from.data() + head_b;
            auto fnv = [](const uint8_t* d, size_t n) -> uint64_t {
                uint64_t h = 14695981039346656037ull;
                for (size_t i = 0; i < n; ++i) { h ^= d[i]; h *= 1099511628211ull; }
                return h;
            };
            const size_t edge = std::min<size_t>(4096, payload_b);
            uint64_t sig = fnv(p, edge) ^ (fnv(p + payload_b - edge, edge) * 0x9e3779b97f4a7c15ull) ^ (uint64_t) pos ^ ((uint64_t) payload_b << 17);
            if (async_ckpt_ring_enabled()) {
                sig ^= fnv(p + (payload_b >> 1), std::min<size_t>(1024, payload_b - (payload_b >> 1))) * 0xff51afd7ed558ccdull;
            }
            const bool hit = (root_state_dev_ != nullptr && root_state_bytes_ == payload_b &&
                              root_state_src_ == from.data() && root_state_sig_ == sig);
            cudaStream_t st = static_cast<cudaStream_t>(rs.stream);
            if (async_ckpt_ring_enabled() && ensure_async_ckpt_ring()) {
                bool gpu_ok = true;
                if (!hit) {
                    if (root_state_cap_ < payload_b) {
                        drain_root_readers_host();
                        if (root_state_dev_) { cudaFree(root_state_dev_); root_state_dev_ = nullptr; root_state_cap_ = 0; }
                        if (cudaMalloc(&root_state_dev_, payload_b) == cudaSuccess) root_state_cap_ = payload_b;
                        else gpu_ok = false;
                    }
                    if (gpu_ok) {
                        // GPU-side ordering: wait for every prior D2D reader stream on root_state_dev_ before overwriting.
                        for (size_t s = 0; s < root_readers_.size() && s < slot_evs_.size(); ++s) {
                            if (root_readers_[s] && slot_evs_[s]) {
                                if (cudaStreamWaitEvent(ckpt_copy_st_, slot_evs_[s], 0) != cudaSuccess) gpu_ok = false;
                                root_readers_[s] = 0;
                            }
                        }
                        if (root_state_ev_ && root_state_ev_recorded_) {
                            if (cudaStreamWaitEvent(ckpt_copy_st_, root_state_ev_, 0) != cudaSuccess) gpu_ok = false;
                            root_state_ev_recorded_ = false;
                        }
                    }
                    if (gpu_ok) {
                        CkptRingSlot& rslot = ckpt_ring_[(size_t) ((ckpt_ring_cursor_++) & (uint64_t) (kCkptRingSlots - 1))];
                        if (rslot.in_flight && rslot.h2d_done) {
                            if (cudaEventSynchronize(rslot.h2d_done) != cudaSuccess) gpu_ok = false;
                            rslot.in_flight = false;
                        }
                        rslot.held_ref.clear();
                        const void* h2d_src = nullptr;
                        if (gpu_ok && allow_direct_pinned && basalt::core::host_range_pinned(p)) {
                            h2d_src = p;   // zero host std::memcpy for already page-locked checkpoint pool blocks
                        } else if (gpu_ok && payload_b <= (256ull << 20)) {
                            if (rslot.host_cap < payload_b) {
                                if (rslot.host_pinned) {
                                    cudaFreeHost(rslot.host_pinned);
                                    rslot.host_pinned = nullptr;
                                    rslot.host_cap = 0;
                                }
                                if (cudaHostAlloc(&rslot.host_pinned, payload_b, cudaHostAllocPortable) == cudaSuccess) {
                                    rslot.host_cap = payload_b;
                                }
                            }
                            if (rslot.host_pinned && rslot.host_cap >= payload_b) {
                                std::memcpy(rslot.host_pinned, p, payload_b);
                                h2d_src = rslot.host_pinned;
                            } else {
                                gpu_ok = false;
                            }
                        } else {
                            gpu_ok = false;
                        }
                        if (gpu_ok) {
                            const bool used_direct = (h2d_src == p);
                            if (cudaMemcpyAsync(root_state_dev_, h2d_src, payload_b, cudaMemcpyHostToDevice, ckpt_copy_st_) != cudaSuccess ||
                                cudaEventRecord(rslot.h2d_done, ckpt_copy_st_) != cudaSuccess ||
                                cudaEventRecord(root_state_upload_ev_, ckpt_copy_st_) != cudaSuccess) {
                                gpu_ok = false;
                            } else {
                                rslot.in_flight = true;
                                if (used_direct) rslot.held_ref = from;
                                root_state_upload_recorded_ = true;
                                root_state_bytes_ = payload_b;
                                root_state_src_ = from.data();
                                root_state_pin_ = from;
                                root_state_sig_ = sig;
                            }
                        }
                    }
                }
                if (gpu_ok && root_state_upload_recorded_) {
                    if (cudaStreamWaitEvent(st, root_state_upload_ev_, 0) != cudaSuccess) gpu_ok = false;
                }
                if (gpu_ok) {
                    size_t off = 0;
                    for (const basalt::core::DeviceRegion& reg : rs.regions) {
                        if (cudaMemcpyAsync(reg.dev, static_cast<const uint8_t*>(root_state_dev_) + off, reg.bytes,
                                            cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
                            gpu_ok = false;
                            break;
                        }
                        off += reg.bytes;
                    }
                    if (gpu_ok) {
                        const size_t sidx = (size_t) active_;
                        if (sidx < slot_evs_.size() && slot_evs_[sidx]) {
                            (void) cudaEventRecord(slot_evs_[sidx], st);
                            root_readers_[sidx] = 1;
                        } else {
                            if (!root_state_ev_) (void) cudaEventCreateWithFlags(&root_state_ev_, cudaEventDisableTiming);
                            if (root_state_ev_) {
                                (void) cudaEventRecord(root_state_ev_, st);
                                root_state_ev_recorded_ = true;
                            }
                        }
                        return session().running_restored(pos, from.data());
                    }
                }
                cudaGetLastError();
                if (ckpt_copy_st_) (void) cudaStreamSynchronize(ckpt_copy_st_);
                root_state_src_ = nullptr;
                root_state_pin_.clear();
            } else {
                bool gpu_ok = true;
                if (!hit) {
                    // v19 W1: Wait only on recorded D2D reader event (not global cudaDeviceSynchronize!) and stage
                    // pageable checkpoints into a reusable pinned host buffer for full PCIe Gen5 DMA H2D bandwidth.
                    if (root_state_ev_ && root_state_ev_recorded_) {
                        (void) cudaStreamWaitEvent(st, root_state_ev_, 0);
                    } else if (root_state_src_ != nullptr) {
                        (void) cudaDeviceSynchronize();
                    }
                    if (root_state_cap_ < payload_b) {
                        if (root_state_dev_) { cudaFree(root_state_dev_); root_state_dev_ = nullptr; root_state_cap_ = 0; }
                        if (cudaMalloc(&root_state_dev_, payload_b) == cudaSuccess) root_state_cap_ = payload_b;
                        else gpu_ok = false;
                    }
                    if (gpu_ok) {
                        const void* h2d_src = p;
                        if (payload_b <= (256ull << 20)) {
                            if (root_state_pinned_cap_ < payload_b) {
                                if (root_state_pinned_) { cudaFreeHost(root_state_pinned_); root_state_pinned_ = nullptr; root_state_pinned_cap_ = 0; }
                                if (cudaMallocHost(&root_state_pinned_, payload_b) == cudaSuccess) root_state_pinned_cap_ = payload_b;
                            }
                            if (root_state_pinned_ && root_state_pinned_cap_ >= payload_b) {
                                std::memcpy(root_state_pinned_, p, payload_b);
                                h2d_src = root_state_pinned_;
                            }
                        }
                        if (cudaMemcpyAsync(root_state_dev_, h2d_src, payload_b, cudaMemcpyHostToDevice, st) != cudaSuccess ||
                            cudaStreamSynchronize(st) != cudaSuccess) {
                            gpu_ok = false;
                        } else {
                            root_state_bytes_ = payload_b;
                            root_state_src_ = from.data();
                            root_state_pin_ = from;
                            root_state_sig_ = sig;
                        }
                    }
                }
                if (gpu_ok) {
                    size_t off = 0;
                    for (const basalt::core::DeviceRegion& reg : rs.regions) {
                        if (cudaMemcpyAsync(reg.dev, static_cast<const uint8_t*>(root_state_dev_) + off, reg.bytes,
                                            cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
                            gpu_ok = false;
                            break;
                        }
                        off += reg.bytes;
                    }
                    if (gpu_ok) {
                        if (!root_state_ev_) (void) cudaEventCreateWithFlags(&root_state_ev_, cudaEventDisableTiming);
                        if (root_state_ev_) {
                            (void) cudaEventRecord(root_state_ev_, st);
                            root_state_ev_recorded_ = true;
                        }
                        return session().running_restored(pos, from.data());
                    }
                    root_state_src_ = nullptr;
                    root_state_pin_.clear();
                }
            }
        }
        std::string e;
        const uint8_t* at = from.data() + rs.head.size();
        if (!ckd.restore({{at, rs.regions}}, (cudaStream_t) rs.stream, e)) return {basalt::model::Status::Error, e};
        if (!rs.peer_regions.empty()) {
            const basalt::core::OnDevice on(rs.peer_device);
            if (!ckd_peer.restore({{at + rs.regions_bytes(), rs.peer_regions}}, (cudaStream_t) rs.peer_stream, e))
                return {basalt::model::Status::Error, e};
        }
        return session().running_restored(pos, from.data());
    }

    /// The pool every chain's checkpoints share (page-locked host blocks, their pages written: what --checkpoint-pool-mib
    /// fits) and the device buffer a save is snapshotted into, held before the models' RAM and VRAM tiers are sized so
    /// they plan beside them.  False when the pool fits fewer than two checkpoints.
    bool reserve_checkpoints() {
        if (o.prompt_cache <= 0) return true;
        const size_t bytes = session().running_bytes();
        uint64_t pool_bytes = (uint64_t) o.checkpoint_pool_mib << 20;
        if (lazy_turn_ckpt() && o.batch > 0 && bytes > 0) {
            // Track #3: Keep at least one kTurnEnd checkpoint per active batch slot (+ kRoot headroom) in
            // host RAM so deep 64-slot multi-turn conversations never evict each other's checkpoints back to
            // kRoot (68K-88K token re-prefill). Pinned staging stays capped by BASALT_PATHB_PIN_CAP_MIB below.
            const uint64_t need = (uint64_t) (o.batch + 9) * (uint64_t) bytes;
            if (need > pool_bytes) pool_bytes = need;
        }
        check_pool = basalt::program::conv_cache::pool_checkpoints(pool_bytes, bytes, o.prompt_cache, o.batch);
        check_bytes = bytes;
        if (bytes == 0) return true;
        if (check_pool == 0) {
            basalt::log::error("basalt serve", "--checkpoint-pool-mib %lld fits fewer than two checkpoints of this model "
                               "(%zu MiB each): raise it, or turn checkpoints off with --prompt-cache 0",
                               (long long) o.checkpoint_pool_mib, (bytes + (1u << 20) - 1) >> 20);
            return false;
        }
        // C-27: When lazy turn checkpoints are on, cap upfront reserved checkpoint blocks to the pinned cap (2 GiB)
        // so 64-slot batch startup does not over-allocate or overflow into pageable staging.
        size_t reserve_blocks = check_pool + 1;
        if (lazy_turn_ckpt() && bytes > 0) {
            static const size_t cap_b = []() -> size_t {
                if (const char* s = std::getenv("BASALT_PATHB_PIN_CAP_MIB"); s && *s) {
                    const long long mb = std::strtoll(s, nullptr, 10);
                    return mb > 0 ? (size_t) mb << 20 : size_t(2048) << 20;
                }
                return async_ckpt_ring_enabled() ? (size_t(4608) << 20) : (size_t(2048) << 20);
            }();
            const size_t max_b = std::max<size_t>(2, cap_b / bytes);
            reserve_blocks = std::min(reserve_blocks, max_b);
        }
        if (!basalt::core::CheckpointBytes::allocator_type::reserve(bytes, reserve_blocks, &basalt::core::kCheckpointPin))
            basalt::log::warn("basalt serve", "checkpoint blocks not reserved: out of host memory");
        else
            basalt::log::info("basalt serve", "checkpoint pool: %zu checkpoints of %.1f MiB and one for a save, %.0f MiB page-locked",
                              check_pool, (double) bytes / 1048576.0, (double) bytes * (double) reserve_blocks / 1048576.0);
        if (std::string e; !ckd.reserve(bytes, e)) basalt::log::warn("basalt serve", "deferred checkpoint copy off: %s", e.c_str());
        basalt::core::RunningState rs;   // a split model's second card keeps a spare of its own part
        if (session().running_state(0, false, rs).ok()) {
            if (!rs.peer_regions.empty()) {
                const basalt::core::OnDevice on(rs.peer_device);
                ckd_peer_dev = rs.peer_device;
                if (std::string e; !ckd_peer.reserve(basalt::core::RunningState::sum(rs.peer_regions), e))
                    basalt::log::warn("basalt serve", "deferred checkpoint copy off on the second card: %s", e.c_str());
            } else if (o.batch > 0 && bytes > rs.head.size() && (bytes - rs.head.size()) >= (1ull << 20)) {
                // Pre-allocate the single GPU root-state shadow buffer BEFORE the KV pool claims free VRAM.
                const size_t payload_b = bytes - rs.head.size();
                if (cudaMalloc(&root_state_dev_, payload_b) == cudaSuccess) {
                    root_state_cap_ = payload_b;
                } else {
                    (void) cudaGetLastError();
                }
            }
        }
        return true;
    }

    // ---- the KV pool (model/adapter.hpp kv_back): a session backs its cells from one pool as its conversation grows, so
    // every slot reaches the whole context while the pool has room. When it is short, idle conversations leave VRAM, the
    // longest idle first: a cached batch slot's, or the solo session's (-1) while no request works in slot 0.
    std::vector<std::pair<double, int>> pool_idle(int keep, bool solo) const {
        std::vector<std::pair<double, int>> idle;
        for (int b = 0; b < (int) bs.size(); ++b) {
            const BSlot& sl = bs[(size_t) b];
            if (b != keep && sl.cached && !sl.active && !sl.partial && !sessions_[(size_t) b]->kv_pinned())
                idle.emplace_back(sl.idle_busy, b);
        }
        if (solo && keep != 0 && !solo_busy && solo_out == nullptr && live_ok && !live.empty() &&
            !sessions_[0]->kv_pinned() &&
            (bs.empty() || (!bs[0].cached && !bs[0].active)))
            idle.emplace_back(solo_idle_busy, -1);
        std::sort(idle.begin(), idle.end());
        return idle;
    }
    /// Idle conversation `b` (a batch slot, -1: the solo session's) out of VRAM and its cells back to the pool: into the RAM
    /// tier outside its budget when RAM admits its capture (ConversationCache::put_slot), else kept only where the disk tier
    /// holds it, else dropped (a running request needs the room more than an idle one).
    void pool_park(int b) {
        drain_ckpt_ring();
        ckd_finish();   // a turn checkpoint's state may still be on its way to the host
        const auto t0 = Clock::now();
        std::vector<int32_t>& ids = b >= 0 ? bs[(size_t) b].ids : live;
        std::vector<ImgKey>& imgs = b >= 0 ? bs[(size_t) b].imgs : live_imgs;
        std::vector<ConvCheckpoint>& cks = b >= 0 ? bs[(size_t) b].checks : checks;
        const bool cvec = b >= 0 ? bs[(size_t) b].cvec : cvec_cached;
        const std::string who = b >= 0 ? "slot " + std::to_string(b) : std::string("the solo session");
        const int active = active_;
        set_active(b >= 0 ? b : 0);
        const int64_t tokens = (int64_t) ids.size();
        const size_t est = session().running_bytes() + session().cells_bytes(tokens) + ids.size() * sizeof(int32_t) +
                           imgs.size() * sizeof(ImgKey);
        const uint64_t floor = std::max({(uint64_t) o.conversation_cache_min_free_mib << 20, disk.enabled() ? disk_floor : 0,
                                         basalt::platform::ram_reserve()});
        const bool keep = o.conversation_cache_min_tokens <= 0 || tokens >= o.conversation_cache_min_tokens;
        bool to_ram = keep && capture_admit(est, floor);
        size_t bytes = 0;
        if (to_ram) {
            basalt::core::SavedConversation image;
            std::string e;
            if (capture(image, ids, imgs, {}, cvec, e)) {
                image.checkpoints = std::move(cks);
                bytes = image.bytes();
                conversations->put_slot(std::move(image), bs.size());
                for (auto& sc : conversations->take_spilled())
                    if (!disk_has(sc.live.ids, sc.live.imgs, sc.checkpoints, sc.cvec)) disk.put(std::move(sc), kDiskQueueCap);
            } else {
                basalt::log::warn("basalt serve", "KV pool: %s's idle conversation could not be captured (%s)", who.c_str(), e.c_str());
                to_ram = false;
            }
        }
        const bool on_disk = !to_ram && keep && disk.enabled() && disk_has(ids, imgs, cks, cvec);
        session().kv_trim(0);
        set_active(active);
        if (b >= 0) bs[(size_t) b].cached = false;
        else live_ok = false;
        ids.clear();
        imgs.clear();
        cks.clear();
        char where[64];
        if (to_ram) std::snprintf(where, sizeof where, "to RAM (%.0f MiB)", (double) bytes / 1048576.0);
        else std::snprintf(where, sizeof where, "%s", on_disk ? "kept on disk only" : keep ? "dropped (RAM below its floor)" : "dropped (below the token minimum)");
        basalt::log::info("basalt serve", "KV pool: %s's idle conversation of %lld tokens left VRAM %s in %.0f ms; %s", who.c_str(),
                          (long long) tokens, where, std::chrono::duration<double, std::milli>(Clock::now() - t0).count(),
                          sessions_[0]->kv_pool_line().c_str());
        if (to_ram) report_conversations();
    }
    /// Slot `b`'s session backs `positions` positions; while the pool is short, idle conversations (other than b's, the solo
    /// one only with `solo`) leave VRAM. Refused when none is left to go.
    basalt::model::Result pool_back_range(int b, int64_t lo, int64_t positions, bool solo) {
        basalt::model::ModelSession& s = *sessions_[(size_t) b];
        basalt::model::Result r = lo > 0 ? s.kv_back_range(lo, positions) : s.kv_back(positions);
        if (r.status != basalt::model::Status::Refused) return r;
        bool noted = false;
        for (const auto& idle : pool_idle(b, solo)) {
            if (!noted)
                basalt::log::info("basalt serve", "KV pool short: slot %d needs %lld positions (from %lld); idle conversations leave VRAM (%s)", b,
                                  (long long) positions, (long long) lo, s.kv_pool_line().c_str());
            noted = true;
            pool_park(idle.second);
            r = lo > 0 ? s.kv_back_range(lo, positions) : s.kv_back(positions);
            if (r.status != basalt::model::Status::Refused) return r;
        }
        return r;
    }
    basalt::model::Result pool_back(int b, int64_t positions, bool solo) {
        return pool_back_range(b, 0, positions, solo);
    }
    /// The active slots that sat out the last round for want of room (none: a new batch request is admitted).
    int pool_waiting() const {
        int n = 0;
        for (size_t b = 0; b < pool_ready_.size() && b < bs.size(); ++b) n += bs[b].active && !pool_ready_[b];
        return n;
    }

    /// Whether any batch slot runs a request (one that may yet give its room back).
    bool batch_running() const {
        for (const BSlot& sl : bs)
            if (sl.active) return true;
        return false;
    }

    basalt::model::ModelSession& session() { return *sessions_[(size_t) active_]; }
    int active_slot() const { return active_; }
    void set_active(int slot) { active_ = slot; }
    void set_slot_sampling(int slot, const basalt::kernels::SamplerParams& sp) { slot_sampling[(size_t) slot] = sp; }
    const basalt::model::ModelDesc& desc() const { return model_.desc(); }
    /// The solo windows' policy (basalt/spec/draft_policy.hpp; the batch windows' is bpolicy): learns this machine's round
    /// times and the drafter's acceptance across requests.
    std::optional<basalt::spec::DraftPolicy> policy;
    /// Prompt lookup (--suffix-draft) for a model whose sessions take copied drafts: the solo request's history.
    bool lookup_on() const { return o.suffix_draft > 0 && sessions_[0]->copy_drafts(); }
    std::optional<basalt::spec::SuffixDrafter> sfx;
    /// --draft-log FILE, opened once.
    FILE* draft_log() {
        static FILE* const f = basalt::platform::open_file_utf8(basalt::core::diagnostics().draft_log, "a");
        return f;
    }
    const std::vector<BlockHash64>& cached_admit_hashes(const std::vector<int32_t>& ids) {
        if (admit_bh_cache_.size() >= 512) admit_bh_cache_.clear();
        const size_t sz = ids.size();
        const int32_t f = sz > 0 ? ids.front() : 0;
        const int32_t m = sz > 0 ? ids[sz >> 1] : 0;
        const int32_t l = sz > 0 ? ids.back() : 0;
        AdmitBhEntry& e = admit_bh_cache_[ids.data()];
        if (e.n != sz || e.first != f || e.mid != m || e.last != l) {
            build_block_hashes_64(ids.data(), sz, e.hashes);
            e.n = sz;
            e.first = f;
            e.mid = m;
            e.last = l;
        }
        return e.hashes;
    }

    void drain_ckpt_ring() override {
        for (CkptRingSlot& slot : ckpt_ring_) {
            if (slot.in_flight && slot.h2d_done) {
                (void) cudaEventSynchronize(slot.h2d_done);
                slot.in_flight = false;
            }
            slot.held_ref.clear();
        }
        root_state_pin_.clear();
        root_state_src_ = nullptr;
    }

private:
    static constexpr int kCkptRingSlots = 4;
    static_assert((kCkptRingSlots & (kCkptRingSlots - 1)) == 0, "kCkptRingSlots must be power of 2");
    struct CkptRingSlot {
        void* host_pinned = nullptr;
        size_t host_cap = 0;
        cudaEvent_t h2d_done = nullptr;
        bool in_flight = false;
        basalt::core::CheckpointBytes held_ref{};  // pins CoW buffer until h2d_done completes
    };
    struct AdmitBhEntry {
        size_t n = 0;
        int32_t first = 0, mid = 0, last = 0;
        std::vector<BlockHash64> hashes;
    };
    void drain_root_readers_host() {
        drain_ckpt_ring();
        for (size_t s = 0; s < root_readers_.size() && s < slot_evs_.size(); ++s) {
            if (root_readers_[s] && slot_evs_[s]) {
                (void) cudaEventSynchronize(slot_evs_[s]);
                root_readers_[s] = 0;
            }
        }
    }
    bool ensure_async_ckpt_ring() {
        if (!ckpt_copy_st_) {
            if (cudaStreamCreateWithFlags(&ckpt_copy_st_, cudaStreamNonBlocking) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
        }
        if (!root_state_upload_ev_) {
            if (cudaEventCreateWithFlags(&root_state_upload_ev_, cudaEventDisableTiming) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
        }
        for (CkptRingSlot& slot : ckpt_ring_) {
            if (!slot.h2d_done) {
                if (cudaEventCreateWithFlags(&slot.h2d_done, cudaEventDisableTiming) != cudaSuccess) {
                    cudaGetLastError();
                    return false;
                }
            }
        }
        if (slot_evs_.size() < sessions_.size()) {
            const size_t old_n = slot_evs_.size();
            slot_evs_.resize(sessions_.size(), nullptr);
            root_readers_.resize(sessions_.size(), 0);
            for (size_t i = old_n; i < slot_evs_.size(); ++i) {
                if (cudaEventCreateWithFlags(&slot_evs_[i], cudaEventDisableTiming) != cudaSuccess) {
                    cudaGetLastError();
                    return false;
                }
            }
        }
        return true;
    }

    bool memory_reply(long long reserve, int64_t slots, std::string* reply) {
        size_t free_b = 0, total_b = 0;
        basalt::core::gpu_mem_info(&free_b, &total_b);
        char line[160];
        char held[48] = "";   // a session with no cache names no slots
        if (slots >= 0) std::snprintf(held, sizeof held, " expert_slots=%lld", (long long) slots);
        std::snprintf(line, sizeof line, "VRAM reserve_mib=%lld%s vram_free_mib=%lld\n", reserve, held,
                      (long long) (free_b >> 20));
        if (reply != nullptr) *reply = line;
        else std::fputs(line, stdout);
        return true;
    }

    std::optional<basalt::program::grammar::PackVocab> vocab_;
    std::vector<uint8_t> pool_ready_;   // per slot: whether it runs in this round (0: it waits for the KV pool)
    basalt::model::LoadedModel& model_;
    std::vector<std::unique_ptr<basalt::model::ModelSession>> sessions_;
    int active_ = 0;
    void* root_state_dev_ = nullptr;
    size_t root_state_cap_ = 0;
    size_t root_state_bytes_ = 0;
    const uint8_t* root_state_src_ = nullptr;
    basalt::core::CheckpointBytes root_state_pin_{};
    uint64_t root_state_sig_ = 0;
    void* root_state_pinned_ = nullptr;
    size_t root_state_pinned_cap_ = 0;
    cudaEvent_t root_state_ev_ = nullptr;
    bool root_state_ev_recorded_ = false;
    cudaStream_t ckpt_copy_st_ = nullptr;
    cudaEvent_t root_state_upload_ev_ = nullptr;
    bool root_state_upload_recorded_ = false;
    CkptRingSlot ckpt_ring_[kCkptRingSlots]{};
    uint64_t ckpt_ring_cursor_ = 0;
    std::vector<cudaEvent_t> slot_evs_;
    std::vector<uint8_t> root_readers_;
    std::unordered_map<const int32_t*, AdmitBhEntry> admit_bh_cache_;
};

class SessionRequest final : public Request {
public:
    explicit SessionRequest(SessionRuntime& runtime) : Request(runtime), rt_(runtime) {}

    static constexpr bool kSpeculates = true;
    /// No adaptive step: the model's tiers move by themselves.
    struct TierStep {
        explicit TierStep(SessionRequest&) {}
        void before_window(int, int, bool) {}
        void after_commit() {}
        void finish() {}
        bool ok() const { return true; }
    };
    Flow decode_begin() { return Flow::proceed; }
    void seed_tiers() {}
    void decode_state_begin() {
        draws_ = 0;
        n_draft_ = 0;
        hybrid_drafts_ = false;
        from_forced_ = false;
        n_forced_ = 0;
        drafts_.assign((size_t) max_window(), 0);
        conf_.assign((size_t) max_window(), 0.0f);
        sbuf_.assign((size_t) max_window(), 0);
        fbuf_.assign((size_t) max_window(), 0);
        if (rt_.sfx && (!in_slot || solo_req))
            rt_.sfx->sync(ids32.data(), ids32.size());
    }
    void decode_stats_begin() {
        // the request begins: the baseline its expert counts are read against
        counts0_ = rt_.session().expert_counts();
        draft_log_ = basalt::core::diagnostics().draft_log.empty() ? nullptr : rt_.draft_log();
        if (draft_log_ != nullptr) {
            std::fprintf(draft_log_, "R temp=%g S=%d\n", (double) req_temperature, max_window());
            std::fflush(draft_log_);
        }
    }
    int max_window() const { return rt_.session().max_window(); }
    int max_verify_window() const { return std::max({1, rt_.session().max_window(), rt_.session().max_verify_window()}); }
    int draft_window() {
        from_forced_ = false;
        n_forced_ = 0;
        if (!first_window && ppl == nullptr && basalt::program::grammar::Guard::forced_span_enabled() &&
            gguard != nullptr && gguard->on()) {
            const int most = (int) std::min<int64_t>(max_window(), most_rows());
            if (most >= 2) {
                static const std::vector<float> kNoBias;
                const std::vector<float>& ub = req_bias_present ? req_bias : kNoBias;
                if ((int) fbuf_.size() < most - 1) fbuf_.resize((size_t) (most - 1));
                const int fk = gguard->propose_forced_span(most - 1, fbuf_.data(), ub);
                if (fk > 0) {
                    from_forced_ = true;
                    n_forced_ = fk;
                    return 1 + fk;
                }
            }
        }
        const int T = rt_.policy->window(conf_.data(), n_draft_);
        return (int) std::max<int64_t>(1, std::min<int64_t>(T, most_rows()));
    }
    // the context's end, or a position the session changes state at (window_limit)
    int64_t most_rows() const {
        const int limit = rt_.session().window_limit(p);
        const int64_t room = runtime_.o.max_context - p;
        return limit > 0 ? std::min<int64_t>(room, limit) : room;
    }
    // a lookup proposal takes the window when its first token is the drafter's (or the drafter has none) and the policy
    // expects more tokens per ms from it
    void lookup_window(int& T, bool& from_sfx, int& sfx_match) {
        if (from_forced_ || !rt_.sfx || first_window || ppl != nullptr) return;
        const int most = (int) std::min<int64_t>(max_window(), most_rows());
        if (most < 2) return;
        const int k = rt_.sfx->propose(most - 1, sbuf_.data());
        sfx_match = rt_.sfx->last_match();
        const bool allow_override = sfx_match >= basalt::spec::SuffixDrafter::LONG_ORDER && (n_draft_ == 0 || conf_[0] < 0.85f);
        if (k <= 0 || (n_draft_ > 0 && sbuf_[0] != drafts_[0] && !allow_override)) return;
        const basalt::spec::DraftPolicy::Pick pk = rt_.policy->choose_window(conf_.data(), n_draft_, k, sfx_match);
        if (pk.lookup) {
            T = std::min(pk.t, most);
            from_sfx = true;
        }
    }
    void fill_drafts(int T, bool from_sfx) {
        if (from_forced_ && !first_window && ppl == nullptr) {
            for (int i = 1; i < T && (i - 1) < n_forced_; ++i) window[(size_t) i] = fbuf_[(size_t) i - 1];
            own_drafts_ = false;
            return;
        }
        for (int i = 1; i < T; ++i) window[(size_t) i] = from_sfx ? sbuf_[(size_t) i - 1] : drafts_[(size_t) i - 1];
        own_drafts_ = !from_sfx;
    }
    // the window's positions backed from the KV pool; a pool that stays short ends the reply on kv_stop
    int before_window(int T, int64_t at) {
        const int b = rt_.active_slot();
        const int64_t want = std::min<int64_t>(at + T, runtime_.o.max_context);
        const basalt::model::Result r = rt_.pool_back(b, want, b != 0);
        if (r.ok()) return 0;
        if (r.status != basalt::model::Status::Refused) {
            runtime_.err = r.message;
            return 2;
        }
        kv_stop = "the KV pool has no room for this conversation to reach " + std::to_string(want) + " positions (" + r.message + ")";
        return 1;
    }
    int32_t* history_stage() {
        history_.resize((size_t) std::max<int64_t>({(int64_t) max_verify_window(), (int64_t) rt_.session().prompt_fold_window(), n - fold_p0}) * hist_n);
        return history_.data();
    }
    void upload_history(int) {}
    void mark_before_run() {}
    bool run_window(int T, int e0, int&) {
        basalt::model::DecodeRequest d;
        d.tokens = window.data();
        d.n_tokens = T;
        d.pos = p;
        const bool tail_only = e0 == T - 1 && T > 1 && req_logprobs < 0 && (gguard == nullptr || !gguard->on()) && ppl == nullptr;
        d.drawn_drafts = own_drafts_ && e0 == 0 && ppl == nullptr && T > 1;
        if (tail_only) d.next_token = &outv[(size_t) e0];
        else (T > 1 ? d.row_tokens : d.next_token) = outv.data();
        d.sampling = &req_sp;
        d.history = hist_n > 0 ? history_.data() + (tail_only ? (size_t) e0 * hist_n : 0) : nullptr;
        d.history_len = hist_n;
        // C-06(b) + Wave 2: Opt-in zero-sync GPU Verify->Draft chain (or CUDA 13.0 If conditional graph) for solo greedy non-grammar windows.
        static const bool chain_draft_on = [] {
            const char* s = std::getenv("BASALT_PATHB_CHAIN_DRAFT");
            const char* c = std::getenv("BASALT_PATHB_COND_GRAPH");
            return (s && std::strcmp(s, "1") == 0) || (c && std::strcmp(c, "1") == 0);
        }();
        if (runtime_.o.stop_eos) {
            int ne = 0;
            for (int64_t eid : runtime_.o.eos_ids) {
                if (ne < 4 && eid >= 0 && eid <= INT32_MAX) d.eos_ids[ne++] = (int32_t) eid;
            }
            d.n_eos = ne;
        }
        if (chain_draft_on && own_drafts_ && e0 == 0 && T > 1 && ppl == nullptr && (gguard == nullptr || !gguard->on()) &&
            req_logprobs < 0 && !req_bias_present && hist_n == 0 && (req_sp.greedy || req_sp.temperature <= 0.0f) &&
            produced_n + T < max_new && p + T + max_window() <= runtime_.o.max_context && max_window() > 1) {
            d.chain_draft_n = drafts_ahead(T, max_window());
        }
        req_sp.counter = draws_;
        basalt::program::ScopedTreeVerifyBridge tree_bridge;
        const basalt::model::Result r = rt_.session().decode_window(d);
        if (r.ok() && tree_bridge.state.used && tree_bridge.state.path_len > 0) {
            const int plen = std::min(tree_bridge.state.path_len, T);
            for (int j = 0; j < plen; ++j) window[(size_t) j] = tree_bridge.state.win_tokens[j];
            if (plen < T) window[(size_t) plen] = (outv[(size_t) plen - 1] == 0) ? 1 : 0;
        }
        refused_ = r.status == basalt::model::Status::Refused;
        if (refused_) basalt::log::warn("basalt serve", "%s", r.message.c_str());
        if (!r.ok()) error_ = r.message;
        return r.ok();
    }
    bool take_held(int) { return false; }
    bool window_failed() const { return false; }
    bool window_refused() const { return refused_; }
    const char* window_error() const { return error_.c_str(); }
    void relax_note_forced(int) {}
    int accept_drafts(int T) {
        if (from_forced_) {
            for (int r = 0; r < T - 1; ++r) outv[(size_t) r] = window[(size_t) r + 1];
        }
        int a = 0;
        while (a < T - 1 && window[(size_t) a + 1] == outv[(size_t) a]) ++a;
        return a;
    }
    bool resample_row(int row, int64_t, const std::vector<float>& bias, int32_t& tok, std::string& e) {
        const basalt::model::Result r = rt_.session().resample_row(row, bias.data(), tok);
        if (!r.ok()) e = r.message;
        return r.ok();
    }
    bool resample_row_bits(int row, int64_t, const std::vector<uint32_t>& bits, const std::vector<float>& user_bias,
                           int32_t& tok, std::string& e) {
        const float* ub = user_bias.size() == (size_t) runtime_.n_vocab ? user_bias.data() : nullptr;
        const basalt::model::Result r = rt_.session().resample_row_bits(row, bits.data(), (int) bits.size(), ub, tok);
        if (!r.ok()) e = r.message;
        return r.ok();
    }
    bool copy_logits(int row, float* out) { return rt_.session().copy_logits(row, out).ok(); }
    bool row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
        return rt_.session().row_logprobs(row0, n, picks, top, out).ok();
    }
    bool after_accept(int, int&, int, bool, bool, bool, bool& hold) {
        hold = false;
        return true;
    }
    void note_draft_probs(bool from_sfx) {
        if (from_sfx || from_forced_) window_conf_.clear();
        else window_conf_.assign(conf_.begin(), conf_.begin() + n_draft_);
    }
    void stamp_before_commit() {}
    // each row's pick is the draw of its own index, whatever the width of the window
    bool commit(int keep, std::string& e, int phase) {
        if (phase != 2) return true;
        draws_ += (uint64_t) keep;
        basalt::model::ModelSession* s = &rt_.session();
        const basalt::model::Result r = s->decode_kept(&s, &keep, 1);
        if (!r.ok()) e = r.message;
        return r.ok();
    }
    void on_token(int32_t tok) {
        if (rt_.sfx) rt_.sfx->append(tok);
    }
    void count_round() {}
    // The next window's drafts start before this window's tokens go out, which run in their shadow.
    template <class After>
    bool draft_next(int T, int a, int e0, int, bool, bool, bool will_draft, After& after_launch) {
        n_draft_ = 0;
        hybrid_drafts_ = false;
        if (!will_draft || max_window() < 2) return true;
        // Skip launching the GPU drafter when prompt lookup already has a long high-confidence exact match at the new tail.
        if (rt_.sfx && ppl == nullptr && a >= e0) {
            int pre_match = 0;
            const int pre_k = rt_.sfx->propose_after(outv.data() + e0, (size_t) (a - e0 + 1), max_window() - 1, sbuf_.data(), &pre_match);
            if (pre_match >= 2 * basalt::spec::SuffixDrafter::LONG_ORDER && pre_k >= basalt::spec::SuffixDrafter::LONG_ORDER &&
                rt_.policy->lookup_rate(pre_match) >= 0.90) {
                after_launch();
                return true;
            }
        }
        if (basalt::program::grammar::Guard::forced_span_enabled() && ppl == nullptr &&
            gguard != nullptr && gguard->on()) {
            static const std::vector<float> kNoBias;
            const std::vector<float>& ub = req_bias_present ? req_bias : kNoBias;
            int32_t probe = 0;
            if (gguard->propose_forced_span(1, &probe, ub) > 0) {
                after_launch();
                return true;
            }
        }
        const int n = drafts_ahead(T, max_window());
        basalt::model::Result r;
        if (solo_dflash_grammar_enabled() && ppl == nullptr && gguard != nullptr && gguard->on()) {
            const size_t words = gguard->allow_bits_words();
            thread_local std::vector<uint32_t> solo_allow;
            static const std::vector<float> kNoBias;
            const std::vector<float>& ub = req_bias_present ? req_bias : kNoBias;
            if (words > 0) {
                if (solo_allow.size() < words) solo_allow.resize(words);
                if (gguard->pack_allow_bits_into(solo_allow.data(), words, ub)) {
                    const uint32_t* ptr = solo_allow.data();
                    basalt::program::ScopedDraftAllowBits scoped(&ptr, (int) words, 1);
                    r = rt_.session().draft_begin(outv[(size_t) a], p + a + 1, n);
                } else {
                    r = rt_.session().draft_begin(outv[(size_t) a], p + a + 1, n);
                }
            } else {
                r = rt_.session().draft_begin(outv[(size_t) a], p + a + 1, n);
            }
        } else {
            r = rt_.session().draft_begin(outv[(size_t) a], p + a + 1, n);
        }
        if (!r.ok()) {
            if (r.status == basalt::model::Status::NotImplemented) return true;
            runtime_.err = r.message;
            return false;
        }
        after_launch();
        // room for every draft the session makes (a block drafter may make more than asked, the policy picks); a draft
        // no window can hold need not be made, but a lookup proposal is matched against the first
        const auto need = [this](const float* c, int j, int m) { return (j == 0 && rt_.sfx) || rt_.policy->may_verify(c, j, m); };
        if (basalt::model::Result r = rt_.session().draft_end(drafts_.data(), conf_.data(), max_window() - 1, n_draft_, need); !r.ok()) {
            runtime_.err = r.message;
            return false;
        }
        static const float conf_boost = [] {
            const char* s = std::getenv("BASALT_PATHB_CONF_BOOST");
            return (s && *s) ? std::strtof(s, nullptr) : 1.0f;
        }();
        static const float conf_boost_lang = [] {
            const char* s = std::getenv("BASALT_PATHB_CONF_BOOST_LANG");
            return (s && *s) ? std::strtof(s, nullptr) : 0.0f;
        }();
        if (n_draft_ > 0) {
            const float eff_boost = (req_temperature <= 0.0f && conf_boost_lang > 0.0f) ? conf_boost_lang : conf_boost;
            if (eff_boost > 0.0f && eff_boost != 1.0f) {
                for (int j = 0; j < n_draft_; ++j) {
                    const float c = std::clamp(conf_[(size_t) j], 1e-6f, 1.0f);
                    conf_[(size_t) j] = std::pow(c, eff_boost);
                }
            }
        }
        // C-26(2): Hybrid drafter -> suffix continuation: find the longest confident draft prefix k in [2..12]
        // with joint(0..k-1) >= 0.50 (replaces dead joint >= 0.60 over all 15 drafts), then extend via suffix index.
        if (rt_.sfx && ppl == nullptr && n_draft_ >= 2 && max_window() - 1 > 2) {
            const int lim_k = std::min(n_draft_, 12);
            double joint = 1.0;
            int best_k = 0;
            for (int i = 0; i < lim_k; ++i) {
                joint *= (double) conf_[(size_t) i];
                if (joint >= 0.50) best_k = i + 1;
                else break;
            }
            if (best_k >= 2 && best_k < max_window() - 1) {
                int32_t ext_buf[basalt::spec::DraftPolicy::kMaxT];
                int tail_match = 0;
                const int ext = rt_.sfx->propose_after(drafts_.data(), (size_t) best_k, max_window() - 1 - best_k,
                                                       ext_buf, &tail_match);
                if (ext > 0 && tail_match >= 6) {
                    const float q = (float) rt_.policy->lookup_rate(tail_match);
                    // Only splice if suffix extends total window or outranks the drafter's next token confidence.
                    if (best_k + ext > n_draft_ || (best_k < n_draft_ && q > conf_[(size_t) best_k])) {
                        for (int j = 0; j < ext; ++j) {
                            drafts_[(size_t) (best_k + j)] = ext_buf[j];
                            conf_[(size_t) (best_k + j)] = q;
                        }
                        n_draft_ = best_k + ext;
                        hybrid_drafts_ = true;
                    }
                }
            }
        }
        return true;
    }
    bool draft_fatal() const { return false; }
    void window_timing(int T, int a, bool from_sfx, Clock::time_point round0, Clock::time_point tw0, Clock::time_point tw1, Clock::time_point) {
        if (draft_log_ == nullptr) return;
        const auto msd = [](Clock::time_point x, Clock::time_point y) { return std::chrono::duration<double, std::milli>(y - x).count(); };
        std::fprintf(draft_log_, "W %d %d %d %.3f %.3f %.3f", T, a, from_sfx ? 1 : 0, msd(round0, tw0), msd(tw0, tw1), msd(tw1, Clock::now()));
        for (float c : window_conf_) std::fprintf(draft_log_, " %.4f", (double) c);
        std::fputc('\n', draft_log_);
    }
    void observe_policy(bool from_sfx, int T, int a, int sfx_match, Clock::time_point round0) {
        if (ppl != nullptr || from_forced_) return;   // a quality gate's or forced-literal window is not drafted
        const double ms = rt_.session().window_cold() ? 0.0 : std::chrono::duration<double, std::milli>(Clock::now() - round0).count();
        if (from_sfx) rt_.policy->observe(true, T, a, sfx_match, ms);
        else rt_.policy->observe_window(window_conf_.data(), T, a, ms);
    }
    void mark_after_window() {}
    void mark_loop_end() {}
    void shed_low() { rt_.shed_if_low(); }
    void stamp_loop_end() {}
    void decode_end() {}

private:
    Flow prepare_image() override;
    Flow admit_room() override;
    Flow decode() override { return decode_loop(*this); }
    Flow make_room() override {
        const int64_t kv_need = std::max<int64_t>(n, incoming ? (int64_t) incoming->live.ids.size() : 0);
        runtime_.park_keep = slot_source;
        rt_.park_idle_for(rt_.active_slot(), kv_need);
        return Flow::proceed;
    }
    bool release_room() override {
        if (rt_.session().trim_kv(n + 4096) > 0) rt_.kv_ceiling_note();
        return true;
    }
    bool checkpoint_mount(const ConvCheckpoint& c) override {
        const basalt::model::Result r = rt_.restore_running_from(c.state_a, (int64_t) c.ids.size(), /*allow_direct_pinned=*/true);
        if (!r.ok()) runtime_.err = r.message;
        return r.ok();
    }
    Flow set_sampling() override {
        hist_n = req_sp.penalty_last_n;
        const basalt::model::Result r = rt_.session().set_logit_bias(req_bias_present ? req_bias.data() : nullptr);
        if (!r.ok()) {
            std::printf("ERR %s\n", r.message.c_str());
            return Flow::next;
        }
        return Flow::proceed;
    }
    Flow read_to(int64_t to) override;
    Flow read_windows(int64_t to, int fw);
    Flow slot_bind() override { rt_.set_active(slot_b); return Flow::proceed; }
    // a slot's prompt lookup history: mount ONE shared Block-0 suffix index across all slots, indexing only the private tail
    void slot_init(BSlot& sl) override {
        if (!rt_.lookup_on()) return;
        if (!sl.sfx)
            sl.sfx = std::make_unique<basalt::spec::SuffixDrafter>(std::max(1, runtime_.o.suffix_draft), 64,
                                                                   (size_t) runtime_.o.max_context + 4096);
        size_t sp_len = 0;
        std::shared_ptr<const basalt::spec::StaticSuffixDict> sp = runtime_.match_shared_sfx(runtime_.live, sp_len);
        const int64_t sfx_root = root_at >= 1024 ? root_at : resume;
        if (!sp && sfx_root >= 1024 && (size_t) sfx_root <= runtime_.live.size()) {
            sp = runtime_.match_or_build_shared_sfx(runtime_.live, (size_t) sfx_root);
            sp_len = sp ? (size_t) sfx_root : 0;
        }
        sl.sfx->set_shared_prefix(std::move(sp), sp_len);
        sl.sfx->sync(runtime_.live.data(), runtime_.live.size());
        sl.sfx->append(x);
    }
    Flow restore_image() override {
        const int64_t positions = (int64_t) incoming->live.ids.size();
        // a conversation stored by a build whose running state had another layout is read again, not mounted
        bool sized = incoming->live.state_a.size() == rt_.session().running_bytes();
        for (const ConvCheckpoint& c : incoming->checkpoints) sized = sized && c.state_a.size() == rt_.session().running_bytes();
        basalt::model::Result r = sized ? rt_.session().restore_cells(incoming->kv, positions)
                                        : basalt::model::Result{basalt::model::Status::Error, "its running state has another size"};
        if (r.ok()) r = rt_.restore_running_from(incoming->live.state_a, positions);
        if (r.ok()) r = rt_.session().set_history(incoming->live.ids.data(), positions);
        if (!r.ok()) {
            basalt::log::warn("basalt serve", "conversation cache: restoring a parked conversation failed (%s); reading the prompt from the start", r.message.c_str());
            incoming.reset();
            runtime_.live.clear();
            runtime_.live_imgs.clear();
            runtime_.checks.clear();
            resume = 0;
            from_live = false;
        }
        return Flow::proceed;
    }
    void adopt_checkpoints() override { runtime_.checks = std::move(incoming->checkpoints); }
    bool slot_leave() override { rt_.set_active(0); return true; }
    void slot_set_sampling(int slot) override { rt_.set_slot_sampling(slot, req_sp); }
    Flow prompt_end() override {
        rt_.session().end_prompt();
        return Flow::proceed;
    }
    bool turn_checkpoint_at_last_token() const override { return true; }
    DoneCounts done_counts() override {
        const basalt::model::ModelSession::ExpertCounts c = rt_.session().expert_counts();
        DoneCounts dc;
        dc.hits = c.hits - counts0_.hits;
        dc.lookups = c.lookups - counts0_.lookups;
        dc.offloaded = c.offloaded - counts0_.offloaded;
        dc.file_blobs = c.files - counts0_.files;
        return dc;
    }
    void report_request(const DoneCounts& dc) override { report_expert_counts(dc); }

    void progress_line(const char* tag, int64_t at_pos) {
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - r0).count();
        basalt::protocol::emit("%s %lld %lld %.0f %.1f\n", tag, (long long) at_pos, (long long) n, ms,
                               ms > 0.0 ? 1000.0 * (double) (at_pos - resume) / ms : 0.0);
    }

    SessionRuntime& rt_;
    std::vector<Block> blocks_;
    std::vector<int32_t> history_;
    uint64_t draws_ = 0;
    bool own_drafts_ = false;
    bool hybrid_drafts_ = false;   // the window's drafts are the drafter's (fill_drafts), not a lookup proposal
    bool from_forced_ = false;
    int n_forced_ = 0;
    std::vector<int32_t> drafts_, sbuf_, fbuf_;
    std::vector<float> conf_, window_conf_;
    int n_draft_ = 0;
    FILE* draft_log_ = nullptr;
    basalt::model::ModelSession::ExpertCounts counts0_;
    std::string error_;
    bool refused_ = false;   // the last window was refused (Status::Refused): the request ends, the engine serves on
    size_t next_block_ = 0;
    double live_ms_ = -1e9;
};

Flow SessionRuntime::run_request() {
    SessionRequest request(*this);
    return request.execute();
}

// Every active slot's next window backed from the KV pool, the longest running first; a slot the pool cannot back sits out
// the round. When none can run, the newest such request ends (finish `room`): its conversation stays cached, so the
// next round's room comes from it.
bool SessionRuntime::next_batch_window() {
    std::vector<int> order;
    for (int b = 0; b < (int) bs.size(); ++b)
        if (bs[(size_t) b].active) order.push_back(b);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return bs[(size_t) a].t0 < bs[(size_t) b].t0; });
    std::vector<uint8_t> was = std::move(pool_ready_);
    pool_ready_.assign(bs.size(), 1);
    int ready = 0, newest = -1;
    for (const int b : order) {
        const BSlot& sl = bs[(size_t) b];
        const int64_t want = std::min<int64_t>(sl.p + sessions_[(size_t) b]->max_window(), o.max_context);
        const basalt::model::Result r = pool_back(b, want, true);
        const bool waited = (size_t) b < was.size() && !was[(size_t) b];
        if (r.ok()) {
            if (waited) basalt::log::info("basalt serve", "KV pool: slot %d goes on at %lld positions", b, (long long) sl.p);
            ++ready;
            continue;
        }
        if (r.status != basalt::model::Status::Refused) {
            std::printf("ERR %s\n", r.message.c_str());
            return false;
        }
        if (sl.stop) {   // a stopped request that cannot run its window ends here
            end_slot(b, "cancel");
            continue;
        }
        pool_ready_[(size_t) b] = 0;
        newest = b;
        if (!waited) basalt::log::info("basalt serve", "KV pool: slot %d waits at %lld positions for room (%s)", b, (long long) sl.p,
                                       r.message.c_str());
    }
    if (ready == 0 && newest >= 0) {
        basalt::log::warn("basalt serve", "KV pool: every running slot waits for room; slot %d's request ends at %lld positions",
                          newest, (long long) bs[(size_t) newest].p);
        end_slot(newest, "room");
        pool_ready_[(size_t) newest] = 1;
        std::fflush(stdout);
        return true;
    }
    return batch_round();
}

// A request's prompt and first window backed from the KV pool before anything moves for it. A batch admission the pool
// cannot back, or one while running slots wait for room, answers BWAIT: the server keeps the request queued until a slot
// ends.
Flow SessionRequest::admit_room() {
    const int b = runtime_.solo_slot >= 0 ? runtime_.solo_slot : runtime_.admit_slot >= 0 ? runtime_.admit_slot : 0;
    const int cap = ppl != nullptr ? max_verify_window() : max_window();
    const int64_t want = std::min<int64_t>(n + cap, runtime_.o.max_context);
    const bool batch = runtime_.admit_slot >= 0;
    int64_t zc_lo = 0;
    if (runtime_.o.prompt_cache > 0 && runtime_.slots_share_cells() && !ids.empty()) {
        int64_t best_match = 0;
        const bool want_cvec = cvec_wanted();
        const bool hashed_scan = async_ckpt_ring_enabled();
        std::vector<int32_t> q32;
        std::vector<BlockHash64> qbh;
        auto ensure_qbh = [&]() {
            if (!q32.empty()) return;
            q32.resize((size_t) n);
            for (int64_t i = 0; i < n; ++i) q32[(size_t) i] = (int32_t) ids[(size_t) i];
            build_block_hashes_64(q32.data(), q32.size(), qbh);
        };
        const auto check_ids = [&](const std::vector<int32_t>& pre, const std::vector<ImgKey>& pre_imgs) {
            if ((int64_t) pre.size() <= best_match || (int64_t) pre.size() >= n) return;
            if (!pre_imgs.empty() || !runtime_.req_imgs.empty()) return;
            const size_t L = pre.size();
            if (pre[L - 1] != (int32_t) ids[L - 1] || pre[0] != (int32_t) ids[0]) return;
            if (hashed_scan && L >= 128) {
                if (pre[L - 2] != (int32_t) ids[L - 2] ||
                    pre[L >> 1] != (int32_t) ids[L >> 1] ||
                    pre[L - 1 - (L >> 3)] != (int32_t) ids[L - 1 - (L >> 3)])
                    return;
                if (best_match > 0 && best_match < (int64_t) L && pre[(size_t) best_match] != (int32_t) ids[(size_t) best_match])
                    return;
                ensure_qbh();
                const std::vector<BlockHash64>& pbh = rt_.cached_admit_hashes(pre);
                if (!pbh.empty() && pbh.size() <= qbh.size() && !(pbh.back() == qbh[pbh.size() - 1]))
                    return;
                if (shared_start_hashed(q32.data(), n, qbh, pre.data(), (int64_t) L, pbh) != (int64_t) L)
                    return;
                best_match = (int64_t) L;
                return;
            }
            for (size_t i = 1; i + 1 < L; ++i)
                if ((int32_t) ids[i] != pre[i]) return;
            best_match = (int64_t) L;
        };
        for (int s = 0; s < (int) runtime_.bs.size(); ++s) {
            const BSlot& sl = runtime_.bs[(size_t) s];
            if (s == b || (!sl.active && !sl.cached) || sl.cvec != want_cvec) continue;
            if (!batch && !sl.active) check_ids(sl.ids, sl.imgs);
            for (const ConvCheckpoint& c : sl.checks) check_ids(c.ids, c.imgs);
        }
        if (batch && runtime_.slot0_solo() && b != 0) {
            const auto& solo_cks = runtime_.solo_out != nullptr ? runtime_.solo_out->checks : runtime_.checks;
            const bool solo_cvec = runtime_.solo_out != nullptr ? runtime_.solo_out->cvec : runtime_.cvec_cached;
            if (solo_cvec == want_cvec)
                for (const ConvCheckpoint& c : solo_cks) check_ids(c.ids, c.imgs);
        }
        if (best_match >= 64) zc_lo = best_match & ~(int64_t) 63;
    }
    basalt::model::Result r;
    if (batch && rt_.pool_waiting() > 0) r = {basalt::model::Status::Refused, "running slots wait for room"};
    else r = rt_.pool_back_range(b, zc_lo, want, b != 0);
    if (r.ok()) return Flow::proceed;
    if (r.status != basalt::model::Status::Refused) {
        std::printf("ERR %s\n", r.message.c_str());
        return Flow::error;
    }
    // nothing runs that could give room back and the idle conversations are out: the pool can never hold this prompt
    if (batch && rt_.batch_running()) {
        basalt::log::info("basalt serve", "KV pool: a request of %lld tokens waits for slot %d (%s)", (long long) n, b, r.message.c_str());
        std::printf("BWAIT %d\n", b);
        runtime_.admit_slot = -1;
    } else {
        std::printf("ERR the KV pool has no room for this prompt (%s)\n", r.message.c_str());
    }
    return Flow::next;
}

// Each run of pad tokens takes the next picture's rows from the request's embeddings file.
Flow SessionRequest::prepare_image() {
    if (const Flow flow = begin_quality_gate(runtime_.o.ppl_base, runtime_.o.ppl_out, max_verify_window()); flow != Flow::proceed) return flow;
    if (!geni) return Flow::proceed;
    std::string bad;
    if (n <= 0) bad = "empty prompt";
    std::FILE* ef = bad.empty() ? basalt::platform::open_file_utf8(emb_path, "rb") : nullptr;
    if (bad.empty() && ef == nullptr) bad = "cannot open " + emb_path;
    const int64_t vpad = runtime_.o.video_pad_id;
    const int64_t expected_embd = rt_.desc().n_embd;
    const auto is_pad = [&](int64_t id) { return id == runtime_.o.image_pad_id || (vpad >= 0 && id == vpad); };
    for (int64_t i = 0; bad.empty() && i < n;) {
        if (!is_pad(ids[(size_t) i])) { ++i; continue; }
        int32_t hdr[5];
        if (std::fread(hdr, sizeof(int32_t), 5, ef) != 5 || hdr[0] != kEmbeddingsMagic || hdr[1] < 1 || hdr[4] < 1 ||
            (expected_embd > 0 && (int64_t) hdr[4] != expected_embd)) {
            bad = "bad embeddings file";
            break;
        }
        // a run is one record's rows: a picture, or one two-frame group of a video (groups sit between their times)
        int64_t run = 0;
        while (i + run < n && run < hdr[1] && ids[(size_t) (i + run)] == ids[(size_t) i]) ++run;
        if (hdr[1] != run || (i + run < n && ids[(size_t) (i + run)] == ids[(size_t) i])) { bad = "the prompt and its images do not match"; break; }
        if ((uint64_t) hdr[1] > (std::numeric_limits<size_t>::max)() / sizeof(float) / (uint64_t) hdr[4]) {
            bad = "bad embeddings file";
            break;
        }
        Block b;
        b.at = i;
        b.n_rows = hdr[1];
        if (hdr[2] > 0 && hdr[3] > 0 && (int64_t) hdr[2] * hdr[3] == hdr[1]) b.grid = {hdr[2], hdr[3]};
        b.rows.resize((size_t) hdr[1] * (size_t) hdr[4]);
        if (std::fread(b.rows.data(), sizeof(float), b.rows.size(), ef) != b.rows.size()) { bad = "short embeddings file"; break; }
        const int64_t grid[3] = {hdr[1], hdr[2], hdr[3]};
        uint64_t h = fnv1a(grid, sizeof grid);
        h = fnv1a(b.rows.data(), b.rows.size() * sizeof(float), h);
        runtime_.req_imgs.push_back({i, h});
        blocks_.push_back(std::move(b));
        i += run;
    }
    if (ef != nullptr) std::fclose(ef);
    if (bad.empty() && is_pad(ids[(size_t) (n - 1)])) bad = "the prompt must end with text";
    if (!bad.empty()) {
        std::printf("ERR %s\n", bad.c_str());
        std::fflush(stdout);
        return Flow::next;
    }
    return Flow::proceed;
}

// Positions at..to: text through the model's prompt path, or a short part before the last token as decode windows,
// pictures as rows, then the checkpoint of a turn or root part.
Flow SessionRequest::read_to(int64_t to) {
    if (at == read_from)
        for (next_block_ = 0; next_block_ < blocks_.size() && blocks_[next_block_].at < at;) ++next_block_;
    const int fw = rt_.session().prompt_fold_window();
    const bool batch_admit = batch_first || (runtime_.slot0_solo() && runtime_.admit_slot == 0);
    static const int64_t batch_defer_max = []() -> int64_t {
        const char* on = std::getenv("BASALT_PATHB_BATCH_PREFILL");
        if (!on || std::strcmp(on, "1") != 0) return kWindowReadMax;
        if (const char* lim = std::getenv("BASALT_PATHB_BATCH_PREFILL_MAX"); lim && *lim)
            return std::max<int64_t>(kWindowReadMax, std::strtoll(lim, nullptr, 10));
        return 1024;   // v19 W1: eliminates serial ckpt_rew prefills on 144-893 tok warm multi-turn deltas
    }();
    const int64_t defer_cap = batch_admit ? batch_defer_max : kWindowReadMax;
    if (fw > 1 && to == n - 1 && to > at && to - at <= defer_cap && next_block_ >= blocks_.size() && ppl == nullptr) {
        // the slot reads it in the batch windows (or packed prefill_batch), its turn checkpoint after them; slot 0 too
        if (batch_admit) {
            batch_first = true;
            defer_read = at;
            fold_p0 = at;
            at = to;
            return Flow::proceed;
        }
        if (const Flow flow = read_windows(to, fw); flow != Flow::proceed) return flow;
    }
    while (at < to) {
        const bool image = next_block_ < blocks_.size() && blocks_[next_block_].at == at;
        basalt::model::Result r;
        if (image) {
            const Block& b = blocks_[next_block_++];
            r = rt_.session().prefill_embeddings(b.rows.data(), b.n_rows, at, b.grid);
            at += b.n_rows;
        } else {
            const int64_t text_end = next_block_ < blocks_.size() ? std::min(to, blocks_[next_block_].at) : to;
            const int chunk = rt_.batch_on() && !rt_.bs[(size_t) rt_.active_slot()].active ? rt_.session().prefill_window_rows() : 0;
            const int64_t end = chunk > 0 ? std::min(text_end, at + chunk) : text_end;
            basalt::model::PrefillRequest pr;
            pr.tokens = ids32.data() + at;
            pr.n_tokens = (int) (end - at);
            pr.pos = at;
            pr.total_tokens = (int) (n - 1 - at);
            pr.rows_after = to - end;
            pr.more = end < n - 1;
            const int64_t base = at;
            pr.progress = [this, base](int k) {
                runtime_.pp_reached = std::max(runtime_.pp_reached, base + k);
                progress_line("PP", base + k);
                basalt::core::progress_beat();
            };
            pr.live = [this, base](int k) {
                basalt::core::progress_beat();
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - r0).count();
                if (ms - live_ms_ < 500.0 && ms >= live_ms_) return;
                live_ms_ = ms;
                progress_line("PL", base + k);
            };
            pr.stop = [this] { return runtime_.halted(); };
            const auto start = end < text_end ? Clock::now() : Clock::time_point{};
            r = rt_.session().prefill_chunk(pr);
            if (!runtime_.halted()) {
                at = end;
                if (r.ok() && at < text_end) {
                    if (!prompt_decode_windows(start, [&] { return rt_.prompt_window_ready(); },
                                               [&] { return rt_.next_batch_window(); })) return Flow::error;
                    if (runtime_.halted()) { cancelled = true; return Flow::quit; }
                    continue;   // the synchronized chunk already reported its progress
                }
            }
        }
        if (r.status == basalt::model::Status::Refused) {   // no room for this prompt: the engine serves on
            basalt::log::warn("basalt serve", "%s", r.message.c_str());
            rt_.session().end_prompt();
            std::printf("ERR %s\n", r.message.c_str());
            return Flow::next;
        }
        if (!r.ok()) {
            basalt::log::error("basalt serve", "%s", r.message.c_str());
            std::printf("ERR %s\n", r.message.c_str());
            return Flow::error;
        }
        if (runtime_.halted()) { cancelled = true; return Flow::quit; }
        runtime_.pp_reached = std::max(runtime_.pp_reached, at);
        progress_line("PP", at);
    }
    const bool skip_turn_ckpt = runtime_.admit_slot >= 0 && to != root_at && runtime_.skip_lazy_turn_ckpt(runtime_.admit_slot, to, read_from);
    if (part_checkpoint(to) && !skip_turn_ckpt &&
        !rt_.checkpoint_at(to, to == root_at ? ConvCheckpoint::kRoot : ConvCheckpoint::kTurnEnd, ids)) {
        std::printf("ERR saving a conversation checkpoint failed: %s\n", runtime_.err.c_str());
        return Flow::error;
    }
    return Flow::proceed;
}

// Positions at..to as decode windows of up to `fw` rows, every row a prompt token: the rows a batch slot reads for the
// same prompt (BSlot::pend), so the cells are the same either way.
Flow SessionRequest::read_windows(int64_t to, int fw) {
    int32_t pick = 0;
    basalt::model::ModelSession* s = &rt_.session();
    while (at < to) {
        int keep = (int) std::min<int64_t>(fw, to - at);
        basalt::model::DecodeRequest d;
        d.tokens = ids32.data() + at;
        d.n_tokens = keep;
        d.pos = at;
        d.next_token = &pick;
        basalt::model::Result r = s->decode_window(d);
        if (r.ok()) r = s->decode_kept(&s, &keep, 1);
        if (!r.ok()) {
            basalt::log::error("basalt serve", "%s", r.message.c_str());
            std::printf("ERR %s\n", r.message.c_str());
            return Flow::error;
        }
        at += keep;
        runtime_.pp_reached = std::max(runtime_.pp_reached, at);
        progress_line("PP", at);
        if (runtime_.halted()) { cancelled = true; return Flow::quit; }
    }
    return Flow::proceed;
}

// ENC <image> <out> [<image> <out> ...]: one `ENC OK <n> <nx> <ny> <ms>` per image, or one `ENC ERR <message>`.
// ENCV <video> <out> [k=v ...] (a model that reads the shared preprocessor's patches): one `ENC OK <groups> <nx> <ny>
// <ms> <time,time,...>`, the file holding one record per two-frame group.
void SessionRuntime::enc_command(const std::string& cmd) {
    const bool video = cmd.rfind("ENCV ", 0) == 0;
    std::vector<std::string> replies;
    std::string fail;
    const auto ms_since = [](Clock::time_point t) { return (int) std::chrono::duration<double, std::milli>(Clock::now() - t).count(); };
    const auto write_record = [&](std::FILE* fo, const std::vector<float>& rows, int n, basalt::model::ImageGrid grid) {
        const int32_t width = n > 0 ? (int32_t) (rows.size() / (size_t) n) : 0;
        const int32_t hdr[5] = {kEmbeddingsMagic, n, grid.nx, grid.ny, width};
        return std::fwrite(hdr, sizeof hdr, 1, fo) == 1 && std::fwrite(rows.data(), sizeof(float), rows.size(), fo) == rows.size();
    };
    if (video) {
        std::string vpath, opath;
        basalt::vision::VideoOptions vo;
        const basalt::vision::Geometry geo;
        vo.group_tokens = geo.max_tokens;
        basalt::vision::Video v;
        const auto te = Clock::now();
        if (!session().reads_patches()) fail = "this model reads no video";
        else if (!basalt::vision::parse_encv(cmd, vpath, opath, vo, fail)) {
        } else if (!basalt::vision::read_video(vpath, vo, v, fail)) {
        } else {
            std::vector<float> patches, rows;
            basalt::vision::patchify_video(v.frames, (int) v.indices.size(), v.canvas, geo, patches);
            const int groups = v.groups(), nx = v.canvas.w / 32, ny = v.canvas.h / 32;
            if (groups <= 0) {
                fail = "video has no frames";
            } else {
                const size_t per = patches.size() / (size_t) groups;
                std::FILE* fo = basalt::platform::open_file_utf8(opath, "wb");
                if (!fo) fail = "cannot write " + opath;
                for (int gi = 0; fail.empty() && gi < groups; ++gi) {
                    const std::vector<float> part(patches.begin() + (ptrdiff_t) (gi * per), patches.begin() + (ptrdiff_t) ((gi + 1) * per));
                    const basalt::model::Result er = session().encode_patches(part, v.canvas.w, v.canvas.h, rows);
                    if (!er.ok()) fail = er.message;
                    else if (!write_record(fo, rows, nx * ny, {nx, ny})) fail = "short write to " + opath;
                }
                if (fo) std::fclose(fo);
                if (fail.empty())
                    replies.push_back("ENC OK " + std::to_string(groups) + " " + std::to_string(nx) + " " + std::to_string(ny) + " " +
                                      std::to_string(ms_since(te)) + " " +
                                      basalt::vision::times_text(basalt::vision::group_times(v.indices, v.fps)));
            }
        }
    } else {
        std::istringstream in(cmd);
        std::string word;
        in >> word;
        std::vector<std::string> words;
        while (in >> word) words.push_back(word);
        if (words.empty() || words.size() % 2 != 0) fail = "expected: ENC <image> <out> ...";
        for (size_t i = 0; i + 1 < words.size() && fail.empty(); i += 2) {
            std::vector<uint8_t> bytes;
            if (std::FILE* fi = basalt::platform::open_file_utf8(words[i], "rb")) {
                uint8_t buf[16384];
                for (size_t got = 0; (got = std::fread(buf, 1, sizeof buf, fi)) > 0;)
                    bytes.insert(bytes.end(), buf, buf + got);
                std::fclose(fi);
            }
            std::vector<float> rows;
            int rows_n = 0;
            basalt::model::ImageGrid grid;
            const auto te = Clock::now();
            const basalt::model::Result er = bytes.empty() ? basalt::model::Result{basalt::model::Status::Error, "cannot read the image " + words[i]}
                                                           : session().encode_image(bytes.data(), bytes.size(), rows, rows_n, grid);
            if (!er.ok()) { fail = er.message; break; }
            std::FILE* fo = basalt::platform::open_file_utf8(words[i + 1], "wb");
            const bool ok = fo && write_record(fo, rows, rows_n, grid);
            if (fo) std::fclose(fo);
            if (!ok) { fail = "cannot write " + words[i + 1]; break; }
            replies.push_back("ENC OK " + std::to_string(rows_n) + " " + std::to_string(grid.nx) + " " + std::to_string(grid.ny) + " " +
                              std::to_string(ms_since(te)));
        }
    }
    session().images_done();
    if (!fail.empty()) std::printf("ENC ERR %s\n", fail.c_str());
    else for (const std::string& r : replies) std::printf("%s\n", r.c_str());
    std::fflush(stdout);
}

}  // namespace

int run_session(CommonOptions& o, basalt::core::ModelFile& file, const basalt::model::ModelAdapter& adapter,
                basalt::model::Started& started) {
    std::string err;
    SessionRuntime runtime(o, file, err, started);
    const basalt::core::GpuLeftRunningExit left_running;
    runtime.pre_ = adapter.pretokenizer();
    return runtime.execute();
}

}  // namespace basalt::program::serve
