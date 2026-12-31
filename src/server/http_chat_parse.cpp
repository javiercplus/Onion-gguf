#include "onion_gguf/server/http_server.hpp"

#include "onion_gguf/runtime/model_bundle.hpp"
#include "onion_gguf/server/http_json.hpp"
#include "onion_gguf/server/http_tool_parse.hpp"
#include "onion_gguf/vision/image_preprocess.hpp"
#include "onion_gguf/vision/vision_encoder.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace onion_gguf {

using namespace detail;

bool HttpServer::parse_chat_request(const JsonValue& root,
                                    ChatCompletionRequest& out,
                                    std::string& err) const {
    if (!root.is_object()) {
        err = "Request body must be a JSON object";
        return false;
    }
    const auto& obj = root.as_object();

    auto msg_it = obj.find("messages");
    if (msg_it == obj.end() || !msg_it->second.is_array() || msg_it->second.as_array().empty()) {
        err = "Missing or empty 'messages' array";
        return false;
    }

    std::vector<ImageAttachment> pending_images;
    out.messages.reserve(msg_it->second.as_array().size());
    for (const auto& m : msg_it->second.as_array()) {
        if (!m.is_object()) {
            err = "Each message must be an object";
            return false;
        }
        const auto& mobj = m.as_object();
        auto r_it = mobj.find("role");
        if (r_it == mobj.end() || !r_it->second.is_string()) {
            err = "Each message requires string 'role'";
            return false;
        }
        ChatMessage cm;
        cm.role = r_it->second.as_string();

        auto c_it = mobj.find("content");
        if (c_it != mobj.end()) {
            if (c_it->second.is_string()) {
                cm.content = c_it->second.as_string();
            } else if (c_it->second.is_array()) {
                for (const auto& part : c_it->second.as_array()) {
                    if (part.is_string()) {
                        cm.content += part.as_string();
                    } else if (part.is_object()) {
                        const auto& pobj = part.as_object();
                        const auto type_it = pobj.find("type");
                        const std::string ptype = (type_it != pobj.end() && type_it->second.is_string())
                                                      ? type_it->second.as_string()
                                                      : "";
                        if (ptype == "image_url") {
                            auto iu_it = pobj.find("image_url");
                            if (iu_it == pobj.end() || !iu_it->second.is_object()) {
                                err = "image_url part must be an object";
                                return false;
                            }
                            auto url_it = iu_it->second.as_object().find("url");
                            if (url_it == iu_it->second.as_object().end() || !url_it->second.is_string()) {
                                err = "image_url.url must be a string";
                                return false;
                            }
                            const std::string& url = url_it->second.as_string();
                            if (url.starts_with("http://") || url.starts_with("https://")) {
                                err = "Remote image URLs are not supported; use data:image/...;base64,...";
                                return false;
                            }
                            ImageAttachment att;
                            try {
                                att.bytes = decode_base64(url);
                            } catch (const std::exception& ex) {
                                err = std::string("Invalid base64 image: ") + ex.what();
                                return false;
                            }
                            att.hash = hash_image_bytes(att.bytes);
                            const size_t img_idx = pending_images.size();
                            pending_images.push_back(att);
                            cm.images.push_back(std::move(att));
                            cm.content += "<|vision_start|>\x1EONION_IMG_" + std::to_string(img_idx) + "\x1E<|vision_end|>";
                        } else if (auto txt_it = pobj.find("text");
                                   txt_it != pobj.end() && txt_it->second.is_string()) {
                            cm.content += txt_it->second.as_string();
                        }
                    }
                }
            } else if (!c_it->second.is_null()) {
                err = "Message 'content' must be a string, array, or null";
                return false;
            }
        }
        if (auto tc_id_it = mobj.find("tool_call_id");
            tc_id_it != mobj.end() && tc_id_it->second.is_string()) {
            cm.tool_call_id = tc_id_it->second.as_string();
        }
        if (auto name_it = mobj.find("name");
            name_it != mobj.end() && name_it->second.is_string()) {
            cm.name = name_it->second.as_string();
        }
        if (auto tcs_it = mobj.find("tool_calls");
            tcs_it != mobj.end() && tcs_it->second.is_array()) {
            for (const auto& tc_val : tcs_it->second.as_array()) {
                if (!tc_val.is_object()) continue;
                const auto& tc_obj = tc_val.as_object();
                auto fn_it = tc_obj.find("function");
                if (fn_it == tc_obj.end() || !fn_it->second.is_object()) continue;
                const auto& fn_obj = fn_it->second.as_object();
                auto fn_name_it = fn_obj.find("name");
                if (fn_name_it == fn_obj.end() || !fn_name_it->second.is_string()) continue;
                ToolCall tc;
                if (auto id_it = tc_obj.find("id"); id_it != tc_obj.end() && id_it->second.is_string()) {
                    tc.id = id_it->second.as_string();
                }
                tc.name = fn_name_it->second.as_string();
                if (auto args_it = fn_obj.find("arguments"); args_it != fn_obj.end()) {
                    tc.arguments = args_it->second.is_string()
                                       ? args_it->second.as_string()
                                       : json_stringify(args_it->second);
                }
                cm.tool_calls.push_back(std::move(tc));
            }
        }
        if (c_it == mobj.end() && cm.tool_calls.empty() && cm.role != "tool") {
            err = "Each message requires 'content' or 'tool_calls'";
            return false;
        }
        out.messages.push_back(std::move(cm));
    }

    if (auto tools_it = obj.find("tools"); tools_it != obj.end() && tools_it->second.is_array()) {
        for (const auto& t_val : tools_it->second.as_array()) {
            if (!t_val.is_object()) continue;
            const auto& t_obj = t_val.as_object();
            auto fn_it = t_obj.find("function");
            const JsonObject* fn_obj = nullptr;
            if (fn_it != t_obj.end() && fn_it->second.is_object()) {
                fn_obj = &fn_it->second.as_object();
            } else if (t_obj.find("name") != t_obj.end()) {
                fn_obj = &t_obj;
            }
            if (!fn_obj) continue;
            auto name_it = fn_obj->find("name");
            if (name_it == fn_obj->end() || !name_it->second.is_string()) continue;
            ToolFunctionDef def;
            def.name = name_it->second.as_string();
            if (auto desc_it = fn_obj->find("description");
                desc_it != fn_obj->end() && desc_it->second.is_string()) {
                def.description = desc_it->second.as_string();
            }
            if (auto params_it = fn_obj->find("parameters"); params_it != fn_obj->end()) {
                def.parameters_json = params_it->second.is_string()
                                          ? params_it->second.as_string()
                                          : json_stringify(params_it->second);
            }
            out.tools.push_back(std::move(def));
        }
    }

    out.tool_choice = "auto";
    if (auto tc_it = obj.find("tool_choice"); tc_it != obj.end()) {
        if (tc_it->second.is_string()) {
            out.tool_choice = tc_it->second.as_string();
        } else if (tc_it->second.is_object()) {
            const auto& tc_obj = tc_it->second.as_object();
            if (auto fn_it = tc_obj.find("function");
                fn_it != tc_obj.end() && fn_it->second.is_object()) {
                const auto& fn_obj = fn_it->second.as_object();
                if (auto n_it = fn_obj.find("name");
                    n_it != fn_obj.end() && n_it->second.is_string()) {
                    out.tool_choice = n_it->second.as_string();
                }
            }
        }
    }

    out.tools_active = !out.tools.empty() && out.tool_choice != "none";
    if (out.tools_active) {
        out.allowed_tool_names.reserve(out.tools.size());
        for (const auto& t : out.tools) {
            if (!t.name.empty()) {
                out.allowed_tool_names.push_back(t.name);
            }
        }
    }

    out.enable_thinking = true;
    if (auto re_it = obj.find("reasoning_effort"); re_it != obj.end() && re_it->second.is_string()) {
        std::string re = re_it->second.as_string();
        for (char& ch : re) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        if (re == "none" || re == "off") {
            out.enable_thinking = false;
        }
    }

    JinjaRenderOptions jinja_opts;
    jinja_opts.add_generation_prompt = true;
    jinja_opts.enable_thinking = out.enable_thinking;
    std::string fallback_warn;
    out.formatted_prompt = resolve_and_format_chat_messages(
        cfg_.chat_template,
        cfg_.custom_chat_template,
        tokenizer_.chat_template(),
        pipeline_.index().hparams().arch,
        out.messages,
        out.tools,
        out.tool_choice,
        jinja_opts,
        &fallback_warn);
    if (!fallback_warn.empty() && cfg_.verbose) {
        std::lock_guard<std::mutex> lck(log_mtx_);
        std::cerr << "[ChatTmpl] " << fallback_warn << "\n" << std::flush;
    }

    out.samp_cfg = SamplingConfig{};
    if (auto it = obj.find("max_tokens"); it != obj.end() && it->second.is_number()) {
        out.max_tokens = std::max(1, it->second.as_int(4096));
    }
    if (auto it = obj.find("max_completion_tokens"); it != obj.end() && it->second.is_number()) {
        out.max_tokens = std::max(1, it->second.as_int(4096));
    }
    if (auto it = obj.find("temperature"); it != obj.end() && it->second.is_number()) {
        out.samp_cfg.temp = static_cast<float>(it->second.as_number(0.7));
        if (out.samp_cfg.temp <= 0.0f) {
            out.samp_cfg.greedy = true;
        }
    }
    if (auto it = obj.find("top_k"); it != obj.end() && it->second.is_number()) {
        out.samp_cfg.top_k = std::max(1, it->second.as_int(40));
    }
    if (auto it = obj.find("top_p"); it != obj.end() && it->second.is_number()) {
        out.samp_cfg.top_p = static_cast<float>(it->second.as_number(0.95));
    }
    if (auto it = obj.find("min_p"); it != obj.end() && it->second.is_number()) {
        out.samp_cfg.min_p = static_cast<float>(it->second.as_number(0.05));
    }
    if (auto it = obj.find("repeat_penalty"); it != obj.end() && it->second.is_number()) {
        out.samp_cfg.repeat_penalty = static_cast<float>(it->second.as_number(1.1));
    }
    if (auto it = obj.find("repeat_last_n"); it != obj.end() && it->second.is_number()) {
        out.samp_cfg.repeat_last_n = std::max(0, it->second.as_int(64));
    }
    if (auto it = obj.find("seed"); it != obj.end() && it->second.is_number()) {
        out.samp_cfg.seed = static_cast<uint64_t>(std::max(0.0, it->second.as_number(42.0)));
    }
    if (auto it = obj.find("stream"); it != obj.end() && it->second.is_bool()) {
        out.stream = it->second.as_bool(false);
    }
    if (auto it = obj.find("stop"); it != obj.end()) {
        if (it->second.is_string() && !it->second.as_string().empty()) {
            out.stop_seqs.push_back(it->second.as_string());
        } else if (it->second.is_array()) {
            for (const auto& s : it->second.as_array()) {
                if (s.is_string() && !s.as_string().empty()) {
                    out.stop_seqs.push_back(s.as_string());
                }
            }
        }
    }

    auto encode_text_segment = [&](const std::string& seg) {
        if (seg.empty()) return;
        if (!tokenizer_.empty()) {
            auto ids = tokenizer_.encode(seg, /*allow_special=*/true);
            out.prompt_ids.insert(out.prompt_ids.end(), ids.begin(), ids.end());
        } else {
            const size_t vocab_sz =
                std::max<size_t>(1, static_cast<size_t>(pipeline_.index().hparams().n_vocab));
            for (unsigned char ch : seg) {
                out.prompt_ids.push_back(static_cast<int32_t>(ch % vocab_sz));
            }
        }
    };

    if (pending_images.empty()) {
        encode_text_segment(out.formatted_prompt);
        if (out.prompt_ids.empty()) {
            out.prompt_ids.push_back(!tokenizer_.empty() && tokenizer_.bos_id() >= 0 ? tokenizer_.bos_id() : 1);
        }
        return true;
    }

    if (!vision_) {
        err = "Image input requires --mmproj to be loaded";
        return false;
    }

    size_t cursor = 0;
    for (size_t k = 0; k < pending_images.size(); ++k) {
        const std::string marker = "\x1EONION_IMG_" + std::to_string(k) + "\x1E";
        const size_t pos = out.formatted_prompt.find(marker, cursor);
        if (pos != std::string::npos) {
            encode_text_segment(out.formatted_prompt.substr(cursor, pos - cursor));
            cursor = pos + marker.size();
        }

        VisionEncodeResult enc;
        try {
            const DecodedImage dec = decode_image_bytes(pending_images[k].bytes);
            const PreprocessedImage prep = preprocess_qwen_vl_image(dec, vision_->model().hparams());
            enc = vision_->encode(prep);
        } catch (const std::exception& ex) {
            err = std::string("Failed to encode image: ") + ex.what();
            return false;
        }

        if (cfg_.verbose && !enc.embeddings.empty()) {
            double sum = 0.0;
            double sq = 0.0;
            float mn = enc.embeddings[0];
            float mx = enc.embeddings[0];
            size_t non_finite = 0;
            for (float v : enc.embeddings) {
                if (!std::isfinite(v)) {
                    ++non_finite;
                    continue;
                }
                mn = std::min(mn, v);
                mx = std::max(mx, v);
                sum += v;
                sq += static_cast<double>(v) * v;
            }
            const double mean = sum / static_cast<double>(enc.embeddings.size());
            const double l2 = std::sqrt(sq / static_cast<double>(std::max(1, enc.n_tokens)));
            std::lock_guard<std::mutex> lck(log_mtx_);
            std::cerr << "[Vision] image #" << k << ": n_tokens=" << enc.n_tokens
                      << ", embd_dim=" << enc.embd_dim
                      << ", min=" << mn << ", max=" << mx
                      << ", mean=" << mean << ", l2_norm=" << l2
                      << ", non_finite=" << non_finite << "\n" << std::flush;
        }

        const size_t start_pos = out.prompt_ids.size();
        for (int p = 0; p < enc.n_tokens; ++p) {
            const int32_t syn_id = make_synthetic_visual_token_id(pending_images[k].hash, p);
            out.prompt_ids.push_back(syn_id);
            const float* emb_ptr = enc.embeddings.data() + static_cast<size_t>(p) * enc.embd_dim;
            out.visual_embeddings.emplace(
                start_pos + static_cast<size_t>(p),
                std::vector<float>(emb_ptr, emb_ptr + enc.embd_dim));
        }
    }
    if (cursor < out.formatted_prompt.size()) {
        encode_text_segment(out.formatted_prompt.substr(cursor));
    }
    return true;
}

size_t HttpServer::compute_static_prefix_len(const ChatCompletionRequest& req) const {
    size_t static_prefix_len = 0;
    if (!cfg_.prefix_cache || req.messages.empty()) {
        return 0;
    }
    std::vector<ChatMessage> sys_only;
    for (const auto& m : req.messages) {
        if (m.role == "system") {
            sys_only.push_back(m);
        } else {
            break;
        }
    }
    if (sys_only.empty() && !req.tools_active) {
        return 0;
    }

    JinjaRenderOptions static_opts;
    static_opts.add_generation_prompt = false;
    static_opts.enable_thinking = req.enable_thinking;
    const std::string static_str = resolve_and_format_chat_messages(
        cfg_.chat_template,
        cfg_.custom_chat_template,
        tokenizer_.chat_template(),
        pipeline_.index().hparams().arch,
        sys_only,
        req.tools,
        req.tool_choice,
        static_opts);
    std::vector<int32_t> static_ids;
    if (!tokenizer_.empty()) {
        static_ids = tokenizer_.encode(static_str, /*allow_special=*/true);
    } else {
        const size_t vocab_sz =
            std::max<size_t>(1, static_cast<size_t>(pipeline_.index().hparams().n_vocab));
        for (unsigned char ch : static_str) {
            static_ids.push_back(static_cast<int32_t>(ch % vocab_sz));
        }
    }
    const size_t lim = std::min(static_ids.size(), req.prompt_ids.size());
    while (static_prefix_len < lim && static_ids[static_prefix_len] == req.prompt_ids[static_prefix_len]) {
        ++static_prefix_len;
    }
    if (static_prefix_len >= req.prompt_ids.size()) {
        static_prefix_len = req.prompt_ids.empty() ? 0 : (req.prompt_ids.size() - 1);
    }
    return static_prefix_len;
}

}  // namespace onion_gguf
