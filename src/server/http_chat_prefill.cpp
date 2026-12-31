#include "onion_gguf/server/http_server.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace onion_gguf {

bool HttpServer::run_prefill(int fd,
                             const ChatCompletionRequest& creq,
                             size_t cached_prefix,
                             size_t& pin_target_pos,
                             bool tools_active,
                             int32_t& pos,
                             std::vector<float>& logits,
                             TelemetryReport& rep) {
    const auto& prompt_ids = creq.prompt_ids;
    bool client_alive = true;
    const size_t eval_tokens = prompt_ids.size() - cached_prefix;
    const auto prefill_t0 = std::chrono::steady_clock::now();
    size_t prefilled_so_far = 0;
    size_t next_progress_mark = 512;

    const bool use_batch_prefill =
        pipeline_.hybrid_prefill_threshold() > 0 &&
        eval_tokens >= pipeline_.hybrid_prefill_threshold() &&
        pipeline_.expert_total_count() > 0;

    if (use_batch_prefill) {
        const size_t prefill_chunk = std::max<size_t>(1, pipeline_.prefill_batch_size());
        std::vector<std::vector<float>> batch_logits;
        size_t i = cached_prefix;
        while (i < prompt_ids.size() && client_alive) {
            if (!running_.load(std::memory_order_acquire) || is_client_disconnected(fd)) {
                client_alive = false;
                if (cfg_.verbose) {
                    std::cerr << "[Abort] client disconnected during prefill; preserved "
                              << cached_prompt_tokens_.size() << " cached tokens\n" << std::flush;
                }
                break;
            }
            size_t chunk = std::min(prefill_chunk, prompt_ids.size() - i);
            if (pin_target_pos > i && pin_target_pos < i + chunk) {
                chunk = pin_target_pos - i;
            }
            pipeline_.run_embedding_batch(
                std::span<const int32_t>(prompt_ids.data() + i, chunk),
                creq.visual_embeddings,
                i,
                pos,
                batch_logits,
                rep,
                /*only_last_logits=*/true);
            pos += static_cast<int32_t>(chunk);
            if (cfg_.prefix_cache) {
                cached_prompt_tokens_.insert(
                    cached_prompt_tokens_.end(),
                    prompt_ids.begin() + static_cast<std::ptrdiff_t>(i),
                    prompt_ids.begin() + static_cast<std::ptrdiff_t>(i + chunk));
            }
            if (i + chunk == prompt_ids.size() && !batch_logits.empty()) {
                logits = std::move(batch_logits.back());
            }
            i += chunk;
            prefilled_so_far += chunk;
            if (pin_target_pos > 0 && i == pin_target_pos) {
                pinned_slot_ = pipeline_.export_kv_snapshot(pin_target_pos);
                pinned_has_tools_ = tools_active;
                if (!active_kv_cache_dir_.empty()) {
                    const std::string& persist_key = tools_active ? (kv_model_key_ + ":tools") : kv_model_key_;
                    save_kv_snapshot_file(active_kv_cache_dir_, pinned_slot_, persist_key);
                }
                if (cfg_.verbose) {
                    std::lock_guard<std::mutex> lck(log_mtx_);
                    std::cerr << "[Pinned Slot #0] anchored "
                              << (tools_active ? "system+tools" : "system") << " prefix ("
                              << pin_target_pos << " tokens, " << std::fixed << std::setprecision(1)
                              << (static_cast<double>(pinned_slot_.total_bytes()) / (1024.0 * 1024.0))
                              << " MiB)\n" << std::flush;
                }
                pin_target_pos = 0;
            }
            if (cfg_.kv_checkpoints > 0 &&
                (context_checkpoints_.empty() || i >= context_checkpoints_.back().pos + cfg_.kv_checkpoints)) {
                record_context_checkpoint(i);
            }
            if (cfg_.verbose && prefilled_so_far >= next_progress_mark && prefilled_so_far < eval_tokens) {
                const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - prefill_t0).count();
                const double tps = sec > 0.0 ? static_cast<double>(prefilled_so_far) / sec : 0.0;
                std::cerr << "[Prefill] " << prefilled_so_far << " / " << eval_tokens
                          << " tokens (" << std::fixed << std::setprecision(1) << tps << " tok/s)...\n" << std::flush;
                while (next_progress_mark <= prefilled_so_far) {
                    next_progress_mark += 512;
                }
            }
        }
    } else {
        for (size_t i = cached_prefix; i < prompt_ids.size() && client_alive; ++i) {
            if (!running_.load(std::memory_order_acquire) || is_client_disconnected(fd)) {
                client_alive = false;
                if (cfg_.verbose) {
                    std::cerr << "[Abort] client disconnected during prefill; preserved "
                              << cached_prompt_tokens_.size() << " cached tokens\n" << std::flush;
                }
                break;
            }
            if (auto vit = creq.visual_embeddings.find(i); vit != creq.visual_embeddings.end()) {
                pipeline_.run_embedding_step(prompt_ids[i], vit->second, pos++, logits, rep);
            } else {
                pipeline_.run_token_step(prompt_ids[i], pos++, logits, rep);
            }
            if (cfg_.prefix_cache) {
                cached_prompt_tokens_.push_back(prompt_ids[i]);
            }
            ++prefilled_so_far;
            if (pin_target_pos > 0 && (i + 1) == pin_target_pos) {
                pinned_slot_ = pipeline_.export_kv_snapshot(pin_target_pos);
                pinned_has_tools_ = tools_active;
                if (!active_kv_cache_dir_.empty()) {
                    const std::string& persist_key = tools_active ? (kv_model_key_ + ":tools") : kv_model_key_;
                    save_kv_snapshot_file(active_kv_cache_dir_, pinned_slot_, persist_key);
                }
                if (cfg_.verbose) {
                    std::lock_guard<std::mutex> lck(log_mtx_);
                    std::cerr << "[Pinned Slot #0] anchored "
                              << (tools_active ? "system+tools" : "system") << " prefix ("
                              << pin_target_pos << " tokens, " << std::fixed << std::setprecision(1)
                              << (static_cast<double>(pinned_slot_.total_bytes()) / (1024.0 * 1024.0))
                              << " MiB)\n" << std::flush;
                }
                pin_target_pos = 0;
            }
            if (cfg_.kv_checkpoints > 0 && ((i + 1) % cfg_.kv_checkpoints == 0)) {
                record_context_checkpoint(i + 1);
            }
            if (cfg_.verbose && prefilled_so_far >= next_progress_mark && prefilled_so_far < eval_tokens) {
                const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - prefill_t0).count();
                const double tps = sec > 0.0 ? static_cast<double>(prefilled_so_far) / sec : 0.0;
                std::cerr << "[Prefill] " << prefilled_so_far << " / " << eval_tokens
                          << " tokens (" << std::fixed << std::setprecision(1) << tps << " tok/s)...\n" << std::flush;
                next_progress_mark += 512;
            }
        }
    }

    return client_alive;
}

}  // namespace onion_gguf
