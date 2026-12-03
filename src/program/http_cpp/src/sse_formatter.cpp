#include "caldera_http/sse_formatter.hpp"

#include "caldera_http/json.hpp"

#include <algorithm>
#include <atomic>
#include <random>

namespace caldera::http {

std::string generate_completion_id(std::string_view prefix) {
    static constexpr char kHex[] = "0123456789abcdef";
    static std::atomic<uint64_t> counter{1};
    thread_local std::mt19937_64 rng([] {
        std::random_device rd;
        return (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd()) ^
               (counter.fetch_add(1, std::memory_order_relaxed) * 0x517CC1B727220A95ull);
    }());
    const uint64_t a = rng();
    const uint64_t b = rng();
    std::string id;
    id.reserve(prefix.size() + 24);
    id.append(prefix);
    for (int i = 0; i < 16; ++i) id.push_back(kHex[(a >> (60 - 4 * i)) & 0xF]);
    for (int i = 0; i < 8; ++i) id.push_back(kHex[(b >> (60 - 4 * i)) & 0xF]);
    return id;
}

// ---- OpenAIChatStreamSession ----

OpenAIChatStreamSession::OpenAIChatStreamSession(std::string id,
                                                 std::string model,
                                                 int64_t created,
                                                 int64_t prompt_tokens,
                                                 bool stream,
                                                 bool thinking,
                                                 const std::vector<ToolMeta>& offered_tools,
                                                 const std::vector<std::string>& stop_sequences,
                                                 const std::vector<int32_t>& eos_ids,
                                                 std::string forced_opening,
                                                 int64_t reasoning_budget,
                                                 int thinking_loop_tokens)
    : id_(std::move(id)),
      model_(std::move(model)),
      created_(created),
      prompt_tokens_(prompt_tokens),
      stream_(stream),
      reasoning_budget_(thinking ? std::max<int64_t>(0, reasoning_budget) : 0),
      thinking_loop_tokens_(thinking ? std::max(0, thinking_loop_tokens) : 0),
      eos_ids_(eos_ids),
      parser_(thinking, offered_tools, stream),
      stops_(stop_sequences) {
    // When thinking is off and a forced opening was appended to the prompt, seed parser with it.
    if (!thinking && !forced_opening.empty()) {
        std::string ignored;
        auto opening_evs = parser_.feed(forced_opening);
        // Any events emitted from forced opening (e.g. tool_start) are kept for emit on start_sse
        // or accumulated in non-streaming mode.
        if (!stream_) {
            handle_events(opening_evs, ignored);
        } else {
            // Buffer into acc or emit on start_sse? We'll process right in start_sse if needed;
            // actually for Inkling2, forced_opening `<|message_model|>f<|content_invoke_tool_json|>{"name":"f","args":`
            // immediately emits tool_start; keep them queued until start_sse!
            for (auto& ev : opening_evs) {
                if (ev.kind == ParserEventKind::ToolStart && ev.call.has_value()) {
                    const int idx = calls_count_++;
                    streamed_index_[ev.call->id] = idx;
                    if (static_cast<size_t>(idx) >= acc_calls_.size()) acc_calls_.resize(static_cast<size_t>(idx) + 1);
                    acc_calls_[static_cast<size_t>(idx)] = {ev.call->id, ev.call->name, ""};
                }
            }
        }
    }
}

bool OpenAIChatStreamSession::is_eos(int32_t id) const noexcept {
    for (int32_t e : eos_ids_) {
        if (e == id) return true;
    }
    return false;
}

void OpenAIChatStreamSession::append_sse_chunk(std::string& out_sse, std::string_view delta_json,
                                               const char* finish_reason,
                                               const std::string* usage_json) const {
    out_sse.append("data: {\"id\":");
    append_json_string(out_sse, id_, false);
    out_sse.append(",\"object\":\"chat.completion.chunk\",\"created\":");
    append_json_int(out_sse, created_);
    out_sse.append(",\"model\":");
    append_json_string(out_sse, model_, false);
    out_sse.append(",\"choices\":[{\"index\":0,\"delta\":");
    out_sse.append(delta_json);
    out_sse.append(",\"finish_reason\":");
    if (finish_reason != nullptr) {
        append_json_string(out_sse, finish_reason, false);
    } else {
        out_sse.append("null");
    }
    out_sse.append("}]");
    if (usage_json != nullptr) {
        out_sse.append(",\"usage\":");
        out_sse.append(*usage_json);
    }
    out_sse.append("}\n\n");
}

void OpenAIChatStreamSession::start_sse(std::string& out_sse) {
    if (!stream_) return;
    append_sse_chunk(out_sse, "{\"role\":\"assistant\",\"content\":\"\"}", nullptr);
    // If forced_opening already triggered tool_start(s) before token 0, emit them right after role chunk.
    for (size_t i = 0; i < acc_calls_.size(); ++i) {
        std::string d = "{\"tool_calls\":[{\"index\":";
        append_json_int(d, static_cast<int64_t>(i));
        d.append(",\"id\":");
        append_json_string(d, acc_calls_[i].id, false);
        d.append(",\"type\":\"function\",\"function\":{\"name\":");
        append_json_string(d, acc_calls_[i].name, false);
        d.append(",\"arguments\":\"\"}}]}");
        append_sse_chunk(out_sse, d, nullptr);
    }
}

void OpenAIChatStreamSession::emit_event(const ParserEvent& ev, std::string& out_sse) {
    if (ev.kind == ParserEventKind::Reasoning && !ev.text.empty()) {
        if (stream_) {
            std::string d = "{\"reasoning_content\":";
            append_json_string(d, ev.text, false);
            d.push_back('}');
            append_sse_chunk(out_sse, d, nullptr);
        } else {
            acc_reasoning_.append(ev.text);
        }
    } else if (ev.kind == ParserEventKind::Content && !ev.text.empty()) {
        if (stream_) {
            std::string d = "{\"content\":";
            append_json_string(d, ev.text, false);
            d.push_back('}');
            append_sse_chunk(out_sse, d, nullptr);
        } else {
            acc_content_.append(ev.text);
        }
    } else if (ev.kind == ParserEventKind::ToolStart && ev.call.has_value()) {
        const int idx = calls_count_++;
        streamed_index_[ev.call->id] = idx;
        if (stream_) {
            std::string d = "{\"tool_calls\":[{\"index\":";
            append_json_int(d, idx);
            d.append(",\"id\":");
            append_json_string(d, ev.call->id, false);
            d.append(",\"type\":\"function\",\"function\":{\"name\":");
            append_json_string(d, ev.call->name, false);
            d.append(",\"arguments\":\"\"}}]}");
            append_sse_chunk(out_sse, d, nullptr);
        } else {
            acc_calls_.push_back({ev.call->id, ev.call->name, ""});
        }
    } else if (ev.kind == ParserEventKind::ToolArgs && ev.call.has_value()) {
        auto it = streamed_index_.find(ev.call->id);
        if (it == streamed_index_.end()) return;
        const int idx = it->second;
        if (stream_) {
            std::string d = "{\"tool_calls\":[{\"index\":";
            append_json_int(d, idx);
            d.append(",\"function\":{\"arguments\":");
            append_json_string(d, ev.text, false);
            d.append("}}]}");
            append_sse_chunk(out_sse, d, nullptr);
        } else if (static_cast<size_t>(idx) < acc_calls_.size()) {
            acc_calls_[static_cast<size_t>(idx)].arguments.append(ev.text);
        }
    } else if (ev.kind == ParserEventKind::ToolCall && ev.call.has_value()) {
        if (streamed_index_.count(ev.call->id)) {
            finished_ids_.insert(ev.call->id);
        } else {
            const int idx = calls_count_++;
            if (stream_) {
                std::string d = "{\"tool_calls\":[{\"index\":";
                append_json_int(d, idx);
                d.append(",\"id\":");
                append_json_string(d, ev.call->id, false);
                d.append(",\"type\":\"function\",\"function\":{\"name\":");
                append_json_string(d, ev.call->name, false);
                d.append(",\"arguments\":");
                append_json_string(d, ev.call->arguments_json, false);
                d.append("}}]}");
                append_sse_chunk(out_sse, d, nullptr);
            } else {
                acc_calls_.push_back({ev.call->id, ev.call->name, ev.call->arguments_json});
            }
        }
    }
}

void OpenAIChatStreamSession::handle_events(const std::vector<ParserEvent>& events, std::string& out_sse) {
    for (const auto& ev : events) {
        if (stops_.active()) {
            if (stops_.hit()) {
                stopped_early_ = true;
                return;
            }
            if (ev.kind == ParserEventKind::Content) {
                std::string safe = stops_.push(ev.text);
                if (!safe.empty()) {
                    emit_event({ParserEventKind::Content, std::move(safe), std::nullopt}, out_sse);
                }
                if (stops_.hit()) {
                    stopped_early_ = true;
                    return;
                }
                continue;
            }
            std::string held = stops_.flush();
            if (!held.empty()) {
                emit_event({ParserEventKind::Content, std::move(held), std::nullopt}, out_sse);
            }
        }
        emit_event(ev, out_sse);
    }
}

bool OpenAIChatStreamSession::on_tokens(const int32_t* ids, size_t n, const ParallelBpeTokenizer& tok,
                                        std::string& out_sse) {
    if (stopped_early_) return true;
    const bool track_wrap = !wrap_requested_ && (reasoning_budget_ > 0 || thinking_loop_tokens_ > 0);
    if (!track_wrap) {
        std::string delta;
        delta.reserve(n * 8);
        for (size_t i = 0; i < n; ++i) {
            const int32_t tid = ids[i];
            if (is_eos(tid)) {
                eos_hit_ = true;
                stopped_early_ = true;
                break;
            }
            ++completion_tokens_;
            utf8_.push_bytes(tok.token_bytes_safe(tid), delta);
        }
        if (!delta.empty()) {
            auto evs = parser_.feed(delta);
            handle_events(evs, out_sse);
        }
        return stopped_early_;
    }

    // Track token-by-token only while still in Between/Reasoning so thinking budget & loop guards fire at an exact clean point.
    std::string piece;
    for (size_t i = 0; i < n; ++i) {
        const int32_t tid = ids[i];
        if (is_eos(tid)) {
            eos_hit_ = true;
            stopped_early_ = true;
            break;
        }
        ++completion_tokens_;
        if (parser_.in_between() || parser_.in_reasoning()) {
            pass1_gen_ids_.push_back(tid);
        }
        const bool was_reasoning = parser_.in_reasoning();
        piece.clear();
        utf8_.push_bytes(tok.token_bytes_safe(tid), piece);
        if (!piece.empty()) {
            auto evs = parser_.feed(piece);
            handle_events(evs, out_sse);
        }
        if (stopped_early_) break;
        if (was_reasoning && parser_.in_reasoning()) {
            ++reasoning_tokens_;
            if (tid == run_id_) ++run_n_;
            else { run_id_ = tid; run_n_ = 1; }
            const bool over_budget = (reasoning_budget_ > 0 && reasoning_tokens_ >= reasoning_budget_);
            const bool looped = (thinking_loop_tokens_ > 0 && run_n_ >= thinking_loop_tokens_);
            if ((over_budget || looped) && !parser_.has_pending_buffer() && !utf8_.pending()) {
                wrap_requested_ = true;
                stopped_early_ = true;
                break;
            }
        } else if (!parser_.in_reasoning()) {
            run_n_ = 0;
            if (!parser_.in_between()) {
                // Model closed thinking cleanly on its own: release Pass-1 history & return to fast path.
                reasoning_budget_ = 0;
                thinking_loop_tokens_ = 0;
                pass1_gen_ids_.clear();
                pass1_gen_ids_.shrink_to_fit();
                if (i + 1 < n) {
                    return on_tokens(ids + i + 1, n - i - 1, tok, out_sse);
                }
                break;
            }
        }
    }
    return stopped_early_;
}

void OpenAIChatStreamSession::begin_pass2(const std::vector<int32_t>& close_ids, const ParallelBpeTokenizer& tok,
                                          std::string& out_sse) {
    std::string delta;
    for (int32_t tid : close_ids) {
        ++completion_tokens_;
        utf8_.push_bytes(tok.token_bytes_safe(tid), delta);
    }
    if (!delta.empty()) {
        auto evs = parser_.feed(delta);
        handle_events(evs, out_sse);
    }
    wrap_requested_ = false;
    stopped_early_ = false;
    reasoning_budget_ = 0;
    thinking_loop_tokens_ = 0;
    run_n_ = 0;
    run_id_ = -1;
    pass1_gen_ids_.clear();
    pass1_gen_ids_.shrink_to_fit();
}

void OpenAIChatStreamSession::on_finish(FinishReason engine_finish, int64_t reused_tokens,
                                        double /*prompt_ms*/, double /*decode_ms*/,
                                        std::string& out_sse) {
    reused_tokens_ = std::min(reused_tokens, prompt_tokens_);
    std::string tail;
    utf8_.flush(tail);
    if (!tail.empty() && !stops_.hit()) {
        auto evs = parser_.feed(tail);
        handle_events(evs, out_sse);
    }
    if (!stops_.hit()) {
        auto fin_evs = parser_.finish();
        handle_events(fin_evs, out_sse);
    }
    if (stops_.active() && !stops_.hit()) {
        std::string held = stops_.flush();
        if (!held.empty()) {
            emit_event({ParserEventKind::Content, std::move(held), std::nullopt}, out_sse);
        }
    }

    const char* raw_fin = (eos_hit_ || stops_.hit()) ? "stop" : finish_reason_str(engine_finish);
    bool all_streamed_finished = true;
    for (const auto& [cid, _] : streamed_index_) {
        if (!finished_ids_.count(cid)) {
            all_streamed_finished = false;
            break;
        }
    }
    const bool whole_calls = (calls_count_ > 0) && all_streamed_finished;
    final_finish_reason_ = (whole_calls && std::string_view(raw_fin) == "stop") ? "tool_calls" : raw_fin;

    if (stream_) {
        std::string usage = "{\"prompt_tokens\":";
        append_json_int(usage, prompt_tokens_);
        usage.append(",\"completion_tokens\":");
        append_json_int(usage, completion_tokens_);
        usage.append(",\"total_tokens\":");
        append_json_int(usage, prompt_tokens_ + completion_tokens_);
        usage.append(",\"prompt_tokens_details\":{\"cached_tokens\":");
        append_json_int(usage, reused_tokens_);
        usage.append("}}");
        append_sse_chunk(out_sse, "{}", final_finish_reason_.c_str(), &usage);
        out_sse.append("data: [DONE]\n\n");
    }
}

void OpenAIChatStreamSession::build_non_streaming_json(std::string& out_json) const {
    out_json.clear();
    out_json.reserve(acc_content_.size() + acc_reasoning_.size() + 512);
    out_json.append("{\"id\":");
    append_json_string(out_json, id_, false);
    out_json.append(",\"object\":\"chat.completion\",\"created\":");
    append_json_int(out_json, created_);
    out_json.append(",\"model\":");
    append_json_string(out_json, model_, false);
    out_json.append(",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
    if (acc_content_.empty()) {
        out_json.append("null");
    } else {
        append_json_string(out_json, acc_content_, false);
    }
    if (!acc_reasoning_.empty()) {
        out_json.append(",\"reasoning_content\":");
        append_json_string(out_json, acc_reasoning_, false);
    }

    // Filter calls if finish_reason != "tool_calls" (drop invalid truncated JSON calls, matching openai_collect)
    std::vector<const AccCall*> kept;
    for (const auto& c : acc_calls_) {
        if (final_finish_reason_ != "tool_calls") {
            JsonDoc chk;
            std::string pe;
            if (!chk.parse(c.arguments, pe)) continue;
        }
        kept.push_back(&c);
    }
    if (!kept.empty()) {
        out_json.append(",\"tool_calls\":[");
        for (size_t i = 0; i < kept.size(); ++i) {
            if (i > 0) out_json.push_back(',');
            out_json.append("{\"id\":");
            append_json_string(out_json, kept[i]->id, false);
            out_json.append(",\"type\":\"function\",\"function\":{\"name\":");
            append_json_string(out_json, kept[i]->name, false);
            out_json.append(",\"arguments\":");
            append_json_string(out_json, kept[i]->arguments, false);
            out_json.append("}}");
        }
        out_json.push_back(']');
    }
    out_json.append("},\"finish_reason\":");
    append_json_string(out_json, final_finish_reason_, false);
    out_json.append("}],\"usage\":{\"prompt_tokens\":");
    append_json_int(out_json, prompt_tokens_);
    out_json.append(",\"completion_tokens\":");
    append_json_int(out_json, completion_tokens_);
    out_json.append(",\"total_tokens\":");
    append_json_int(out_json, prompt_tokens_ + completion_tokens_);
    out_json.append(",\"prompt_tokens_details\":{\"cached_tokens\":");
    append_json_int(out_json, reused_tokens_);
    out_json.append("}}}");
}

// ---- OpenAICompletionStreamSession ----

OpenAICompletionStreamSession::OpenAICompletionStreamSession(std::string id,
                                                             std::string model,
                                                             int64_t created,
                                                             int64_t prompt_tokens,
                                                             bool stream,
                                                             bool echo,
                                                             std::string prompt_text,
                                                             std::string suffix_text,
                                                             const std::vector<std::string>& stop_sequences,
                                                             const std::vector<int32_t>& eos_ids)
    : id_(std::move(id)),
      model_(std::move(model)),
      created_(created),
      prompt_tokens_(prompt_tokens),
      stream_(stream),
      echo_(echo),
      prompt_text_(std::move(prompt_text)),
      suffix_text_(std::move(suffix_text)),
      eos_ids_(eos_ids),
      stops_(stop_sequences) {}

bool OpenAICompletionStreamSession::is_eos(int32_t id) const noexcept {
    for (int32_t e : eos_ids_) {
        if (e == id) return true;
    }
    return false;
}

void OpenAICompletionStreamSession::append_sse_chunk(std::string& out_sse, std::string_view text,
                                                     const char* finish_reason) const {
    out_sse.append("data: {\"id\":");
    append_json_string(out_sse, id_, false);
    out_sse.append(",\"object\":\"text_completion.chunk\",\"created\":");
    append_json_int(out_sse, created_);
    out_sse.append(",\"model\":");
    append_json_string(out_sse, model_, false);
    out_sse.append(",\"choices\":[{\"index\":0,\"text\":");
    append_json_string(out_sse, text, false);
    out_sse.append(",\"finish_reason\":");
    if (finish_reason != nullptr) append_json_string(out_sse, finish_reason, false);
    else out_sse.append("null");
    out_sse.append("}]}\n\n");
}

bool OpenAICompletionStreamSession::on_tokens(const int32_t* ids, size_t n, const ParallelBpeTokenizer& tok,
                                              std::string& out_sse) {
    if (stopped_early_) return true;
    std::string delta;
    delta.reserve(n * 8);
    for (size_t i = 0; i < n; ++i) {
        const int32_t tid = ids[i];
        if (is_eos(tid)) {
            eos_hit_ = true;
            stopped_early_ = true;
            break;
        }
        ++completion_tokens_;
        utf8_.push_bytes(tok.token_bytes_safe(tid), delta);
    }
    if (!delta.empty()) {
        std::string safe = stops_.active() ? stops_.push(delta) : std::move(delta);
        if (!safe.empty()) {
            if (stream_) append_sse_chunk(out_sse, safe, nullptr);
            else acc_text_.append(safe);
        }
        if (stops_.hit()) stopped_early_ = true;
    }
    return stopped_early_;
}

void OpenAICompletionStreamSession::on_finish(FinishReason engine_finish, int64_t reused_tokens, std::string& out_sse) {
    reused_tokens_ = std::min(reused_tokens, prompt_tokens_);
    std::string tail;
    utf8_.flush(tail);
    if (!tail.empty() && !stops_.hit()) {
        std::string safe = stops_.active() ? stops_.push(tail) : std::move(tail);
        if (!safe.empty()) {
            if (stream_) append_sse_chunk(out_sse, safe, nullptr);
            else acc_text_.append(safe);
        }
    }
    if (stops_.active() && !stops_.hit()) {
        std::string held = stops_.flush();
        if (!held.empty()) {
            if (stream_) append_sse_chunk(out_sse, held, nullptr);
            else acc_text_.append(held);
        }
    }
    final_finish_reason_ = (eos_hit_ || stops_.hit()) ? "stop" : finish_reason_str(engine_finish);
    if (stream_) {
        append_sse_chunk(out_sse, "", final_finish_reason_.c_str());
        out_sse.append("data: [DONE]\n\n");
    }
}

void OpenAICompletionStreamSession::build_non_streaming_json(std::string& out_json) const {
    out_json.clear();
    std::string full_text;
    if (echo_) {
        full_text.reserve(prompt_text_.size() + acc_text_.size() + suffix_text_.size());
        full_text.append(prompt_text_);
        full_text.append(acc_text_);
        full_text.append(suffix_text_);
    } else {
        full_text = acc_text_;
    }
    out_json.append("{\"id\":");
    append_json_string(out_json, id_, false);
    out_json.append(",\"object\":\"text_completion\",\"created\":");
    append_json_int(out_json, created_);
    out_json.append(",\"model\":");
    append_json_string(out_json, model_, false);
    out_json.append(",\"choices\":[{\"index\":0,\"text\":");
    append_json_string(out_json, full_text, false);
    out_json.append(",\"finish_reason\":");
    append_json_string(out_json, final_finish_reason_, false);
    out_json.append(",\"stop_reason\":");
    if (stops_.hit_sequence().has_value()) {
        append_json_string(out_json, *stops_.hit_sequence(), false);
    } else {
        out_json.append("null");
    }
    out_json.append("}],\"usage\":{\"prompt_tokens\":");
    append_json_int(out_json, prompt_tokens_);
    out_json.append(",\"completion_tokens\":");
    append_json_int(out_json, completion_tokens_);
    out_json.append(",\"total_tokens\":");
    append_json_int(out_json, prompt_tokens_ + completion_tokens_);
    out_json.append("}}");
}

}  // namespace caldera::http
