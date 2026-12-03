// src/program/serve/prompt_handles.cpp - prompts held by handle, and what the idle slots hold of them (--batch).
#include "prefix_anchor.hpp"
#include "state.hpp"

namespace basalt::program::serve {

const std::vector<int32_t>* Runtime::idle_ids(int b) const {
    if (b < 0 || (size_t) b >= bs.size() || bs[(size_t) b].active) return nullptr;
    // slot 0 beside a solo session holds that session's conversation in place
    if (b == 0 && slot0_solo() && live_ok && !live.empty()) return &live;
    return bs[(size_t) b].cached && !bs[(size_t) b].ids.empty() ? &bs[(size_t) b].ids : nullptr;
}

std::vector<Runtime::SlotMeet> Runtime::slot_meets(const std::vector<int32_t>& prompt, bool media,
                                                   const std::vector<BlockHash64>* prompt_hashes) const {
    std::vector<SlotMeet> out(bs.size());
    const auto bytes = [this](int32_t id) { return token_bytes(id); };
    std::vector<BlockHash64> local_ph;
    const std::vector<BlockHash64>* ph = prompt_hashes;
    if (ph == nullptr && prompt.size() >= 128) {
        build_block_hashes_64(prompt.data(), prompt.size(), local_ph);
        ph = &local_ph;
    }
    const auto ensure_bh = [](const std::vector<int32_t>& ids, std::vector<BlockHash64>& cache,
                              const int32_t*& ptr, size_t& n_c, int32_t& f_c, int32_t& l_c) -> const std::vector<BlockHash64>& {
        const size_t sz = ids.size();
        const int32_t f = sz > 0 ? ids.front() : 0;
        const int32_t l = sz > 0 ? ids.back() : 0;
        if (ptr != ids.data() || n_c != sz || f_c != f || l_c != l) {
            build_block_hashes_64(ids.data(), sz, cache);
            ptr = ids.data();
            n_c = sz;
            f_c = f;
            l_c = l;
        }
        return cache;
    };
    for (size_t b = 0; b < bs.size(); ++b) {
        const std::vector<int32_t>* h = idle_ids((int) b);
        if (h == nullptr) continue;
        out[b].held = (int64_t) h->size();
        const int64_t n = (int64_t) prompt.size();
        int64_t shared = 0;
        if (ph != nullptr && !ph->empty() && h->size() >= 128) {
            const bool is_live = (h == &live);
            const auto& hh = is_live
                ? ensure_bh(live, live_bh_cache_, live_bh_ptr_, live_bh_n_, live_bh_first_, live_bh_last_)
                : ensure_bh(bs[b].ids, bs[b].bh_cache, bs[b].bh_ptr, bs[b].bh_n, bs[b].bh_first, bs[b].bh_last);
            shared = shared_start_hashed(prompt.data(), n, *ph, h->data(), (int64_t) h->size(), hh);
        } else {
            shared = shared_start(prompt.data(), n, h->data(), (int64_t) h->size());
        }
        int64_t match = slot_cover(prompt.data(), n, h->data(), (int64_t) h->size(), shared,
                                   !media && text_tokenizer_note.empty(), bytes);
        // a checkpoint the prompt continues: the slot's canonical history, past the reply the model wrote in tokens
        // the client never sends back (its thinking), so the ids part but the bytes of the reply do not.  Counted only
        // inside what the slot's ids share, so a system prompt both conversations start with names neither.
        const auto& cks = b == 0 && slot0_solo() && live_ok && !live.empty() ? checks : bs[b].checks;
        for (const ConvCheckpoint& c : cks) {
            const int64_t cl = (int64_t) c.ids.size();
            if (cl > match && cl <= shared && cl < n &&
                basalt::core::conversation_ids_equal(c.ids.data(), c.ids.size(), prompt.data()))
                match = cl;
        }
        out[b].match = match;
    }
    return out;
}

uint64_t Runtime::hold_prompt(HeldPrompt&& p) {
    if (p.block_hashes.empty() && p.ids.size() >= 128)
        build_block_hashes_64(p.ids.data(), p.ids.size(), p.block_hashes);
    auto sp = std::make_shared<const HeldPrompt>(std::move(p));
    std::lock_guard<std::mutex> lk(gent_mu);
    const uint64_t handle = ++gent_seq;
    while (prompts.size() >= prompts_cap()) prompts.erase(prompts.begin());   // a request that never freed its prompt
    prompts[handle] = std::move(sp);
    return handle;
}

void Runtime::take_prompt_ids(const std::string& cmd) {
    HeldPrompt p;
    const char* at = cmd.c_str() + 7;
    while (*at == ' ') ++at;
    if (std::strncmp(at, "img", 3) == 0) {
        p.media = true;
        at += 3;
    }
    std::vector<int64_t> v;
    std::string pe;
    if (!cli::parse_i64_list(at, v, pe)) {
        std::printf("PROMPT ERR bad request: %s\n", pe.c_str());
        std::fflush(stdout);
        return;
    }
    p.ids.assign(v.begin(), v.end());
    const size_t n = p.ids.size();
    const uint64_t handle = hold_prompt(std::move(p));
    std::printf("PROMPT %llu %zu\n", (unsigned long long) handle, n);
    std::fflush(stdout);
}

void Runtime::prompt_command(const std::string& cmd) {
    const uint64_t handle = std::strtoull(cmd.c_str() + 6, nullptr, 10);
    if (cmd.rfind("PFREE ", 0) == 0) {
        std::lock_guard<std::mutex> lk(gent_mu);
        prompts.erase(handle);
        return;
    }
    // v19 W1: Zero-copy shared_ptr lookup (eliminates 644 KB x 64 copy-by-value under gent_mu!).
    std::shared_ptr<const HeldPrompt> p;
    {
        std::lock_guard<std::mutex> lk(gent_mu);
        const auto it = prompts.find(handle);
        if (it == prompts.end()) {
            std::printf("ERR the held prompt is gone\n");
            std::fflush(stdout);
            return;
        }
        p = it->second;
    }
    std::string reply = "PMATCH " + std::to_string((unsigned long long) handle);
    for (const SlotMeet& m : slot_meets(p->ids, p->media, &p->block_hashes))
        reply += " " + std::to_string((long long) m.match) + ":" + std::to_string((long long) m.held);
    std::printf("%s\n", reply.c_str());
    std::fflush(stdout);
}

}  // namespace basalt::program::serve
