#include "onion_gguf/server/http_server.hpp"

#include "onion_gguf/server/http_json.hpp"
#include "onion_gguf/server/http_tool_parse.hpp"
#include "onion_gguf/memory/kv_cache.hpp"

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace onion_gguf {

using namespace detail;

void HttpServer::handle_health(int fd) {
    const std::string json =
        std::string("{\"status\":\"ok\",\"backend\":\"") +
        json_escape(pipeline_.backend_name()) +
        "\",\"pinned_layers\":" + std::to_string(pipeline_.pinned_layers()) +
        ",\"total_layers\":" + std::to_string(pipeline_.index().hparams().n_layers) +
        ",\"active_requests\":" + std::to_string(scheduler_.active_count()) +
        ",\"max_concurrent\":" + std::to_string(scheduler_.max_concurrent()) +
        ",\"queued_requests\":" + std::to_string(scheduler_.queued_count()) +
        ",\"max_queue_size\":" + std::to_string(scheduler_.max_queue_size()) +
        ",\"unified_kv\":" + (cfg_.unified_kv ? "true" : "false") +
        ",\"kv_checkpoints\":" + std::to_string(cfg_.kv_checkpoints) + "}";
    send_json_response(fd, 200, "OK", json);
}

void HttpServer::handle_models(int fd) {
    const std::string json =
        std::string("{\"object\":\"list\",\"data\":[{\"id\":\"") +
        json_escape(cfg_.model_id) +
        "\",\"object\":\"model\",\"owned_by\":\"onion-gguf\"}]}";
    send_json_response(fd, 200, "OK", json);
}

size_t HttpServer::pinned_slot_token_count() const {
    return pinned_slot_.tokens.size();
}

bool HttpServer::pinned_slot_has_tools() const {
    return pinned_has_tools_;
}

void HttpServer::handle_cache_stats(int fd) {
    std::lock_guard<std::mutex> lock(inference_mtx_);
    const size_t active_tokens = std::min(cached_prompt_tokens_.size(), pipeline_.kv_cached_token_count());
    const size_t dir_bytes = active_kv_cache_dir_.empty() ? 0 : kv_snapshot_dir_bytes(active_kv_cache_dir_);

    std::ostringstream oss;
    oss << "{"
        << "\"active_tokens\":" << active_tokens
        << ",\"kv_cached_tokens\":" << pipeline_.kv_cached_token_count()
        << ",\"ctx_size\":" << pipeline_.ctx_size()
        << ",\"pinned_slot\":{\"tokens\":" << pinned_slot_.tokens.size()
        << ",\"has_tools\":" << (pinned_has_tools_ ? "true" : "false")
        << ",\"bytes\":" << pinned_slot_.total_bytes() << "}"
        << ",\"prefix_slots\":[";
    for (size_t i = 0; i < prefix_slots_.size(); ++i) {
        if (i > 0) oss << ",";
        oss << "{\"index\":" << i
            << ",\"tokens\":" << prefix_slots_[i].tokens.size()
            << ",\"bytes\":" << prefix_slots_[i].total_bytes() << "}";
    }
    oss << "]"
        << ",\"context_checkpoints\":" << context_checkpoints_.size()
        << ",\"kv_cache_dir\":{\"path\":\"" << json_escape(active_kv_cache_dir_) << "\""
        << ",\"bytes\":" << dir_bytes
        << ",\"read_mbps\":" << std::fixed << std::setprecision(1) << kv_cache_dir_mbps_ << "}"
        << ",\"dynamic_expert_cache\":{\"enabled\":"
        << (pipeline_.is_dynamic_expert_cache_enabled() ? "true" : "false")
        << ",\"vram_experts\":" << pipeline_.expert_vram_count()
        << ",\"ram_experts\":" << pipeline_.expert_ram_count()
        << ",\"total_experts\":" << pipeline_.expert_total_count()
        << ",\"total_swaps\":" << pipeline_.total_expert_swaps() << "}"
        << "}";
    send_json_response(fd, 200, "OK", oss.str());
}

void HttpServer::handle_cache_clear(int fd) {
    if (scheduler_.active_count() > 0 || scheduler_.queued_count() > 0) {
        send_error_with_type(fd, 409, "Conflict", "Cannot clear cache while requests are active or queued",
                             "conflict_error");
        return;
    }
    std::unique_lock<std::mutex> lock(inference_mtx_, std::try_to_lock);
    if (!lock.owns_lock() || scheduler_.active_count() > 0 || scheduler_.queued_count() > 0) {
        send_error_with_type(fd, 409, "Conflict", "Cannot clear cache while inference is in progress",
                             "conflict_error");
        return;
    }

    pipeline_.reset_kv_cache();
    cached_prompt_tokens_.clear();
    context_checkpoints_.clear();
    prefix_slots_.clear();
    pinned_slot_ = KvSnapshot{};
    pinned_has_tools_ = false;
    const size_t files_removed = active_kv_cache_dir_.empty() ? 0 : clear_kv_snapshot_dir(active_kv_cache_dir_);

    {
        std::lock_guard<std::mutex> lck(log_mtx_);
        std::cerr << "[Cache] cleared in-memory KV/prefix slots + " << files_removed
                  << " persisted file(s)\n" << std::flush;
    }
    const std::string json =
        std::string("{\"status\":\"cleared\",\"files_removed\":") + std::to_string(files_removed) + "}";
    send_json_response(fd, 200, "OK", json);
}

void HttpServer::record_context_checkpoint(size_t pos) {
    if (!cfg_.prefix_cache || cfg_.kv_checkpoints == 0 || pos == 0 || !pipeline_.has_recurrent_state()) {
        return;
    }
    if (!context_checkpoints_.empty() && context_checkpoints_.back().pos == pos) {
        return;
    }
    // Thin older checkpoints if > 64 stored to bound RAM usage cleanly
    if (context_checkpoints_.size() >= 64) {
        std::vector<ContextCheckpoint> thinned;
        thinned.reserve(33);
        for (size_t i = 0; i < context_checkpoints_.size(); i += 2) {
            thinned.push_back(std::move(context_checkpoints_[i]));
        }
        context_checkpoints_ = std::move(thinned);
    }
    ContextCheckpoint cp;
    cp.pos = pos;
    cp.recurrent_data = pipeline_.export_recurrent_state();
    if (!cp.recurrent_data.empty()) {
        context_checkpoints_.push_back(std::move(cp));
    }
}

void HttpServer::save_active_prefix_slot() {
    const size_t eff_slots = cfg_.unified_kv ? std::max(cfg_.kv_slots, cfg_.max_concurrent) : cfg_.kv_slots;
    if (!cfg_.prefix_cache || eff_slots <= 1 || !pipeline_.supports_kv_snapshot()) {
        return;
    }
    const size_t active_len = std::min(cached_prompt_tokens_.size(), pipeline_.kv_cached_token_count());
    if (active_len == 0) {
        return;
    }
    // Avoid duplicating an already-saved identical token sequence
    for (auto it = prefix_slots_.begin(); it != prefix_slots_.end(); ++it) {
        if (it->tokens.size() == active_len &&
            std::equal(it->tokens.begin(), it->tokens.end(), cached_prompt_tokens_.begin())) {
            KvSnapshot existing = std::move(*it);
            prefix_slots_.erase(it);
            prefix_slots_.push_back(std::move(existing));
            return;
        }
    }
    KvSnapshot snap = pipeline_.export_kv_snapshot(active_len);
    if (snap.tokens.empty()) {
        return;
    }
    const size_t max_stored = eff_slots - 1;
    while (prefix_slots_.size() >= max_stored && !prefix_slots_.empty()) {
        prefix_slots_.erase(prefix_slots_.begin());
    }
    prefix_slots_.push_back(std::move(snap));
}

size_t HttpServer::prepare_prefix_cache(const std::vector<int32_t>& prompt_ids) {
    if (!cfg_.prefix_cache) {
        cached_prompt_tokens_.clear();
        prefix_slots_.clear();
        pipeline_.reset_kv_cache();
        return 0;
    }

    auto compute_lcp = [](const std::vector<int32_t>& cached, const std::vector<int32_t>& prompt) -> size_t {
        const size_t limit = std::min(cached.size(), prompt.size());
        size_t n = 0;
        while (n < limit && cached[n] == prompt[n]) {
            ++n;
        }
        if (n >= prompt.size() && !prompt.empty()) {
            n = prompt.size() - 1;
        }
        return n;
    };

    const bool has_recurrent = pipeline_.has_recurrent_state();
    // For recurrent (SSM/KDA/DeltaNet) models, a snapshot can only be restored at its exact checkpoint length.
    auto usable_lcp = [&](const KvSnapshot& snap) -> size_t {
        if (snap.tokens.empty()) return 0;
        const size_t lcp = compute_lcp(snap.tokens, prompt_ids);
        if (has_recurrent) {
            return (!snap.recurrent_data.empty() && lcp == snap.tokens.size()) ? lcp : 0;
        }
        return lcp;
    };

    size_t active_lcp = std::min(
        compute_lcp(cached_prompt_tokens_, prompt_ids),
        pipeline_.match_kv_prefix(prompt_ids));

    // For recurrent models (qwen4exp / bailingmoe3), rewind to the latest Context Checkpoint <= active_lcp
    size_t checkpoint_idx = context_checkpoints_.size();
    size_t checkpoint_pos = 0;
    if (has_recurrent && active_lcp < cached_prompt_tokens_.size()) {
        for (size_t i = context_checkpoints_.size(); i > 0; --i) {
            if (context_checkpoints_[i - 1].pos <= active_lcp) {
                checkpoint_idx = i - 1;
                checkpoint_pos = context_checkpoints_[i - 1].pos;
                break;
            }
        }
        active_lcp = checkpoint_pos;
    }

    // Check pinned_slot_ (Slot 0: IDE system+tools prefix, immune to LRU eviction)
    const size_t pinned_lcp = usable_lcp(pinned_slot_);

    size_t best_slot_idx = prefix_slots_.size();
    size_t best_slot_lcp = std::max(active_lcp, pinned_lcp);
    bool use_pinned_slot = (pinned_lcp > active_lcp);

    const size_t eff_slots = cfg_.unified_kv ? std::max(cfg_.kv_slots, cfg_.max_concurrent) : cfg_.kv_slots;
    if (eff_slots > 1 && pipeline_.supports_kv_snapshot()) {
        for (size_t s = 0; s < prefix_slots_.size(); ++s) {
            const size_t lcp = usable_lcp(prefix_slots_[s]);
            if (lcp > best_slot_lcp) {
                best_slot_lcp = lcp;
                best_slot_idx = s;
                use_pinned_slot = false;
            }
        }
    }

    if (use_pinned_slot && pinned_lcp > 0) {
        save_active_prefix_slot();
        pipeline_.import_kv_snapshot(pinned_slot_, pinned_lcp);
        context_checkpoints_.clear();
        cached_prompt_tokens_.assign(
            prompt_ids.begin(),
            prompt_ids.begin() + static_cast<std::ptrdiff_t>(pinned_lcp));
        record_context_checkpoint(pinned_lcp);
        if (cfg_.verbose) {
            std::cerr << "[Prefix Cache] restored PINNED Slot #0 (system+tools): reused "
                      << pinned_lcp << "/" << prompt_ids.size() << " tokens\n" << std::flush;
        }
        return pinned_lcp;
    }

    if (best_slot_idx < prefix_slots_.size() && best_slot_lcp > 0) {
        KvSnapshot winner = std::move(prefix_slots_[best_slot_idx]);
        prefix_slots_.erase(prefix_slots_.begin() + static_cast<std::ptrdiff_t>(best_slot_idx));
        save_active_prefix_slot();
        pipeline_.import_kv_snapshot(winner, best_slot_lcp);
        context_checkpoints_.clear();
        cached_prompt_tokens_.assign(
            prompt_ids.begin(),
            prompt_ids.begin() + static_cast<std::ptrdiff_t>(best_slot_lcp));
        record_context_checkpoint(best_slot_lcp);
        if (winner.tokens.size() > best_slot_lcp) {
            const size_t max_stored = eff_slots > 1 ? (eff_slots - 1) : 0;
            while (prefix_slots_.size() >= max_stored && !prefix_slots_.empty()) {
                prefix_slots_.erase(prefix_slots_.begin());
            }
            if (max_stored > 0) {
                prefix_slots_.push_back(std::move(winner));
            }
        }
        if (cfg_.verbose) {
            std::cerr << "[Prefix Cache] restored RAM slot: reused " << best_slot_lcp
                      << "/" << prompt_ids.size() << " tokens\n" << std::flush;
        }
        return best_slot_lcp;
    }

    // Save current active prefix to a RAM slot before truncating/resetting when context diverges
    if (eff_slots > 1 && pipeline_.supports_kv_snapshot() &&
        !cached_prompt_tokens_.empty() && active_lcp < cached_prompt_tokens_.size()) {
        save_active_prefix_slot();
    }

    if (has_recurrent && checkpoint_idx < context_checkpoints_.size() && checkpoint_pos > 0) {
        pipeline_.restore_recurrent_checkpoint(checkpoint_pos, context_checkpoints_[checkpoint_idx].recurrent_data);
        context_checkpoints_.resize(checkpoint_idx + 1);
        cached_prompt_tokens_.assign(
            prompt_ids.begin(),
            prompt_ids.begin() + static_cast<std::ptrdiff_t>(checkpoint_pos));
        if (cfg_.verbose) {
            std::cerr << "[Context Checkpoint] rewound to pos=" << checkpoint_pos
                      << " (reused " << checkpoint_pos << "/" << prompt_ids.size()
                      << " tokens, stride=" << cfg_.kv_checkpoints << ")\n" << std::flush;
        }
        return checkpoint_pos;
    }

    if (active_lcp > 0) {
        pipeline_.truncate_kv_cache(active_lcp);
        while (!context_checkpoints_.empty() && context_checkpoints_.back().pos > active_lcp) {
            context_checkpoints_.pop_back();
        }
    } else {
        pipeline_.reset_kv_cache();
        context_checkpoints_.clear();
    }
    cached_prompt_tokens_.assign(
        prompt_ids.begin(),
        prompt_ids.begin() + static_cast<std::ptrdiff_t>(active_lcp));
    return active_lcp;
}

}  // namespace onion_gguf
