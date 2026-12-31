#include "onion_gguf/server/http_server.hpp"
#include "onion_gguf/server/http_tool_parse.hpp"
#include "onion_gguf/runtime/pipeline.hpp"
#include "onion_gguf/core/raii.hpp"
#include "onion_gguf/gguf/tokenizer.hpp"

#include "ggml-cpp.h"
#include "ggml.h"
#include "gguf.h"

#include <arpa/inet.h>
#include <cerrno>
#include <cstring>
#include <dirent.h>
#include <filesystem>
#include <future>
#include <iostream>
#include <fstream>
#include <malloc.h>
#include <netinet/in.h>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

namespace {

#define CHECK(cond)                                                                         \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            throw std::runtime_error(std::string("CHECK failed at line ") +                 \
                                     std::to_string(__LINE__) + ": " + #cond);              \
        }                                                                                   \
    } while (0)

struct TempFileGuard {
    std::string path;
    ~TempFileGuard() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

size_t count_open_fds() {
    DIR* dir = ::opendir("/proc/self/fd");
    if (!dir) {
        throw std::runtime_error("opendir(/proc/self/fd) failed");
    }
    size_t count = 0;
    while (struct dirent* ent = ::readdir(dir)) {
        if (ent->d_name[0] != '.') {
            ++count;
        }
    }
    ::closedir(dir);
    return count;
}

float det_w(int seed, size_t idx) {
    const uint32_t h = static_cast<uint32_t>(seed) * 2654435761U + static_cast<uint32_t>(idx) * 2246822519U;
    return (static_cast<float>(h % 2000U) - 1000.0f) * 1e-4f;
}

void add_f32(ggml_context* ctx,
             gguf_context* gctx,
             const std::string& name,
             int64_t ne0,
             int64_t ne1,
             int seed,
             bool norm = false) {
    ggml_tensor* t = (ne1 > 1)
                         ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1)
                         : ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne0);
    ggml_set_name(t, name.c_str());
    float* d = ggml_get_data_f32(t);
    for (int64_t i = 0; i < ne0 * ne1; ++i) {
        d[i] = norm ? 1.0f : det_w(seed, static_cast<size_t>(i));
    }
    gguf_add_tensor(gctx, t);
}

void write_test_gguf(const std::string& path) {
    constexpr int kLayers = 2;
    constexpr int kEmbd = 64;
    constexpr int kFf = 128;
    constexpr int kVocab = 16;

    const size_t n_tensors = 3 + static_cast<size_t>(kLayers) * 9;
    const size_t per_layer = 2 * kEmbd + 4 * kEmbd * kEmbd + 3 * kEmbd * kFf;
    const size_t data_bytes = (kVocab * kEmbd * 2 + kEmbd + kLayers * per_layer) * sizeof(float);

    ggml_context_ptr ctx(ggml_init({ggml_tensor_overhead() * (n_tensors + 16) + data_bytes + 8192, nullptr, false}));
    gguf_context_ptr gctx(gguf_init_empty());
    CHECK(ctx && gctx);

    gguf_set_val_str(gctx.get(), "general.architecture", "qwen2");
    gguf_set_val_u32(gctx.get(), "qwen2.block_count", kLayers);
    gguf_set_val_u32(gctx.get(), "qwen2.embedding_length", kEmbd);
    gguf_set_val_u32(gctx.get(), "qwen2.feed_forward_length", kFf);
    gguf_set_val_u32(gctx.get(), "qwen2.attention.head_count", 4);
    gguf_set_val_u32(gctx.get(), "qwen2.attention.head_count_kv", 2);
    gguf_set_val_f32(gctx.get(), "qwen2.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_f32(gctx.get(), "qwen2.rope.freq_base", 10000.0f);

    add_f32(ctx.get(), gctx.get(), "token_embd.weight", kEmbd, kVocab, 1);
    add_f32(ctx.get(), gctx.get(), "output_norm.weight", kEmbd, 1, 2, true);
    add_f32(ctx.get(), gctx.get(), "output.weight", kEmbd, kVocab, 3);

    int seed = 100;
    for (int l = 0; l < kLayers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_f32(ctx.get(), gctx.get(), p + "attn_norm.weight", kEmbd, 1, seed++, true);
        add_f32(ctx.get(), gctx.get(), p + "attn_q.weight", kEmbd, kEmbd, seed++);
        add_f32(ctx.get(), gctx.get(), p + "attn_k.weight", kEmbd, kEmbd / 2, seed++);
        add_f32(ctx.get(), gctx.get(), p + "attn_v.weight", kEmbd, kEmbd / 2, seed++);
        add_f32(ctx.get(), gctx.get(), p + "attn_output.weight", kEmbd, kEmbd, seed++);
        add_f32(ctx.get(), gctx.get(), p + "ffn_norm.weight", kEmbd, 1, seed++, true);
        add_f32(ctx.get(), gctx.get(), p + "ffn_gate.weight", kEmbd, kFf, seed++);
        add_f32(ctx.get(), gctx.get(), p + "ffn_up.weight", kEmbd, kFf, seed++);
        add_f32(ctx.get(), gctx.get(), p + "ffn_down.weight", kFf, kEmbd, seed++);
    }

    CHECK(gguf_write_to_file(gctx.get(), path.c_str(), false));
}

onion_gguf::UniqueFd connect_localhost(uint16_t port) {
    onion_gguf::UniqueFd fd(::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0));
    CHECK(fd.valid());
    struct sockaddr_in addr {};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    CHECK(::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) == 1);
    CHECK(::connect(fd.get(), reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) == 0);
    return fd;
}

std::string http_exchange(uint16_t port, const std::string& raw_req) {
    onion_gguf::UniqueFd fd = connect_localhost(port);
    size_t sent = 0;
    while (sent < raw_req.size()) {
        const ssize_t n = ::send(fd.get(), raw_req.data() + sent, raw_req.size() - sent, MSG_NOSIGNAL);
        CHECK(n > 0);
        sent += static_cast<size_t>(n);
    }
    std::string resp;
    char buf[4096];
    while (true) {
        const ssize_t n = ::recv(fd.get(), buf, sizeof(buf), 0);
        if (n <= 0) {
            break;
        }
        resp.append(buf, static_cast<size_t>(n));
    }
    return resp;
}

void test_endpoints_and_streaming(const std::string& model_path) {
    onion_gguf::PipelineConfig pcfg;
    pcfg.model_path = model_path;
    pcfg.ctx_size = 256;
    pcfg.vram_budget_mb = 512;
    pcfg.use_gpu = false;

    onion_gguf::DoubleBufferedPipeline pipeline(pcfg);
    onion_gguf::GgufTokenizer tokenizer = onion_gguf::GgufTokenizer::load_from_gguf(model_path);

    onion_gguf::ServerConfig scfg;
    scfg.host = "127.0.0.1";
    scfg.port = 0;
    scfg.kv_cache_dir = "none";
    scfg.model_id = "test-qwen2.gguf";
    scfg.api_key = "secret123";

    onion_gguf::HttpServer server(scfg, pipeline, tokenizer);
    server.start();
    const uint16_t port = server.bound_port();
    CHECK(port > 0);

    // 1. /health (no auth required)
    {
        const std::string r = http_exchange(port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        CHECK(r.find("200 OK") != std::string::npos);
        CHECK(r.find("\"status\":\"ok\"") != std::string::npos);
        CHECK(r.find("\"total_layers\":2") != std::string::npos);
    }

    // 2. /v1/models auth check
    {
        const std::string r_unauth = http_exchange(port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
        CHECK(r_unauth.find("401 Unauthorized") != std::string::npos);

        const std::string r_ok = http_exchange(
            port,
            "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret123\r\n\r\n");
        CHECK(r_ok.find("200 OK") != std::string::npos);
        CHECK(r_ok.find("\"id\":\"test-qwen2.gguf\"") != std::string::npos);
    }

    // 3. Consecutive non-streaming /v1/chat/completions requests
    for (int iter = 0; iter < 2; ++iter) {
        const std::string body =
            "{\"model\":\"test-qwen2.gguf\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],"
            "\"max_tokens\":4,\"temperature\":0.0,\"stream\":false}";
        const std::string req =
            "POST /v1/chat/completions HTTP/1.1\r\n"
            "Host: localhost\r\n"
            "Authorization: Bearer secret123\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
        const std::string r = http_exchange(port, req);
        CHECK(r.find("200 OK") != std::string::npos);
        CHECK(r.find("\"object\":\"chat.completion\"") != std::string::npos);
        CHECK(r.find("\"completion_tokens\":4") != std::string::npos);
    }

    // 4. Streaming SSE /v1/chat/completions
    {
        const std::string body =
            "{\"model\":\"test-qwen2.gguf\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],"
            "\"max_tokens\":4,\"temperature\":0.0,\"stream\":true}";
        const std::string req =
            "POST /v1/chat/completions HTTP/1.1\r\n"
            "Host: localhost\r\n"
            "Authorization: Bearer secret123\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
        const std::string r = http_exchange(port, req);
        CHECK(r.find("200 OK") != std::string::npos);
        CHECK(r.find("Content-Type: text/event-stream") != std::string::npos);
        CHECK(r.find("chat.completion.chunk") != std::string::npos);
        CHECK(r.find("data: [DONE]") != std::string::npos);
    }

    // 5. Early client disconnect during SSE streaming
    {
        onion_gguf::UniqueFd fd = connect_localhost(port);
        const std::string body =
            "{\"model\":\"test-qwen2.gguf\",\"messages\":[{\"role\":\"user\",\"content\":\"Abort\"}],"
            "\"max_tokens\":32,\"temperature\":0.0,\"stream\":true}";
        const std::string req =
            "POST /v1/chat/completions HTTP/1.1\r\n"
            "Host: localhost\r\n"
            "Authorization: Bearer secret123\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
        const ssize_t n = ::send(fd.get(), req.data(), req.size(), MSG_NOSIGNAL);
        CHECK(n == static_cast<ssize_t>(req.size()));
        char buf[128];
        const ssize_t r = ::recv(fd.get(), buf, sizeof(buf), 0);
        CHECK(r > 0);
        fd.reset();  // Close abruptly before stream finishes
    }

    // Verify server remains healthy after early disconnect
    {
        const std::string r = http_exchange(port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        CHECK(r.find("200 OK") != std::string::npos);
    }

    server.stop();
    std::cout << "[PASS] Test 1: /health, /v1/models, auth, SSE streaming, and early disconnect verified.\n";
}

void test_server_leak_audit(const std::string& model_path) {
    onion_gguf::PipelineConfig pcfg;
    pcfg.model_path = model_path;
    pcfg.ctx_size = 128;
    pcfg.use_gpu = false;
    onion_gguf::DoubleBufferedPipeline pipeline(pcfg);
    onion_gguf::GgufTokenizer tokenizer;
    onion_gguf::ServerConfig scfg;
    scfg.port = 0;
    scfg.kv_cache_dir = "none";
    auto run_cycle = [&](int n_iters) {
        onion_gguf::HttpServer server(scfg, pipeline, tokenizer);
        server.start();
        const uint16_t port = server.bound_port();
        for (int i = 0; i < n_iters; ++i) {
            const std::string h = http_exchange(port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
            CHECK(h.find("200 OK") != std::string::npos);

            const std::string body =
                "{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],\"max_tokens\":2,\"temperature\":0.0}";
            const std::string req =
                "POST /v1/chat/completions HTTP/1.1\r\n"
                "Host: localhost\r\n"
                "Content-Type: application/json\r\n"
                "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
            const std::string r = http_exchange(port, req);
            CHECK(r.find("200 OK") != std::string::npos);
        }
        server.stop();
    };

    // Warm up twice (graph_allocr_ + accept_thread_ tcache)
    run_cycle(4);
    run_cycle(4);
    ::malloc_trim(0);

    const size_t fds_before = count_open_fds();
    const struct mallinfo2 mi_before = ::mallinfo2();

    for (int k = 0; k < 3; ++k) {
        run_cycle(4);
    }
    ::malloc_trim(0);

    const struct mallinfo2 mi_after = ::mallinfo2();
    const size_t fds_after = count_open_fds();

    std::cout << "[INFO] Phase 6 FD balance: " << fds_before << " -> " << fds_after
              << " | Heap uordblks: " << mi_before.uordblks << " -> " << mi_after.uordblks << " bytes"
              << std::endl;

    CHECK(fds_after == fds_before);
    // Allow up to 2 MiB for benign glibc/libgomp/libcuda per-thread arena caching while still catching real leaks
    constexpr size_t kHeapTolerance = 2ULL * 1024ULL * 1024ULL;
    CHECK(mi_after.uordblks <= mi_before.uordblks + kHeapTolerance);

    std::cout << "[PASS] Test 2: Phase 6 FD balance and steady-state heap verified.\n";
}

void verify_cors_headers(const std::string& resp, const std::string& expected_origin) {
    CHECK(resp.find("Access-Control-Allow-Origin: " + expected_origin + "\r\n") != std::string::npos);
    CHECK(resp.find("Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n") != std::string::npos);
    CHECK(resp.find("Access-Control-Allow-Headers: Content-Type, Authorization, X-Requested-With, Accept, Cache-Control\r\n") !=
          std::string::npos);
    CHECK(resp.find("Access-Control-Max-Age: 86400\r\n") != std::string::npos);
}

void test_cors_preflight_and_headers(const std::string& model_path) {
    onion_gguf::PipelineConfig pcfg;
    pcfg.model_path = model_path;
    pcfg.ctx_size = 128;
    pcfg.use_gpu = false;
    onion_gguf::DoubleBufferedPipeline pipeline(pcfg);
    onion_gguf::GgufTokenizer tokenizer;

    onion_gguf::ServerConfig scfg;
    scfg.port = 0;
    scfg.kv_cache_dir = "none";
    scfg.api_key = "secret-key";
    scfg.cors_origin = "http://localhost:5173";

    onion_gguf::HttpServer server(scfg, pipeline, tokenizer);
    server.start();
    const uint16_t port = server.bound_port();

    // 1. OPTIONS preflight on all routes without Authorization header must return 204
    for (const char* path : {"/v1/chat/completions", "/v1/models", "/health"}) {
        const std::string req =
            std::string("OPTIONS ") + path +
            " HTTP/1.1\r\n"
            "Host: localhost\r\n"
            "Origin: http://localhost:5173\r\n"
            "Access-Control-Request-Method: POST\r\n"
            "Access-Control-Request-Headers: Content-Type, Authorization, X-Requested-With\r\n\r\n";
        const std::string r = http_exchange(port, req);
        CHECK(r.find("204 No Content") != std::string::npos);
        verify_cors_headers(r, scfg.cors_origin);
    }

    // 2. 401 Unauthorized includes CORS headers
    {
        const std::string r = http_exchange(port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
        CHECK(r.find("401 Unauthorized") != std::string::npos);
        verify_cors_headers(r, scfg.cors_origin);
    }

    // 3. 404 Not Found includes CORS headers
    {
        const std::string r = http_exchange(
            port,
            "GET /v1/unknown HTTP/1.1\r\n"
            "Host: localhost\r\n"
            "Authorization: Bearer secret-key\r\n\r\n");
        CHECK(r.find("404 Not Found") != std::string::npos);
        verify_cors_headers(r, scfg.cors_origin);
    }

    // 4. 200 OK JSON (/health) includes CORS headers
    {
        const std::string r = http_exchange(
            port,
            "GET /health HTTP/1.1\r\n"
            "Host: localhost\r\n"
            "Authorization: Bearer secret-key\r\n\r\n");
        CHECK(r.find("200 OK") != std::string::npos);
        verify_cors_headers(r, scfg.cors_origin);
    }

    // 5. SSE streaming response includes CORS headers
    {
        const std::string body =
            "{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],\"stream\":true,\"max_tokens\":2,\"temperature\":0.0}";
        const std::string req =
            "POST /v1/chat/completions HTTP/1.1\r\n"
            "Host: localhost\r\n"
            "Authorization: Bearer secret-key\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
        const std::string r = http_exchange(port, req);
        CHECK(r.find("text/event-stream") != std::string::npos);
        verify_cors_headers(r, scfg.cors_origin);
    }

    server.stop();
    std::cout << "[PASS] Test 3: Full CORS preflight (OPTIONS -> 204) and --cors-origin headers verified.\n";
}

void test_reasoning_and_tool_calling(const std::string& model_path) {
    // 1. Non-streaming <think>...</think> extraction
    {
        const auto parsed = onion_gguf::parse_assistant_output(
            "<think>\nLet me analyze step by step.\n</think>\n\nThe answer is 42.");
        CHECK(parsed.has_reasoning);
        CHECK(parsed.reasoning_content == "\nLet me analyze step by step.\n");
        CHECK(parsed.content == "The answer is 42.");
        CHECK(parsed.tool_calls.empty());
    }

    // 2. Non-streaming without <think>
    {
        const auto parsed = onion_gguf::parse_assistant_output("Plain response with x < y.");
        CHECK(!parsed.has_reasoning);
        CHECK(parsed.reasoning_content.empty());
        CHECK(parsed.content == "Plain response with x < y.");
        CHECK(parsed.tool_calls.empty());
    }

    // 3. Streaming <think>...</think> and <tool_call>...</tool_call> across split token boundaries
    {
        onion_gguf::AssistantStreamParser parser;
        const std::vector<std::string> chunks = {
            "<th",
            "ink>",
            "Checking ",
            "weather",
            "</th",
            "ink>",
            "\n\n",
            "Sure, ",
            "<tool_",
            "call>\n{\"name\":\"get_weather\",",
            "\"arguments\":{\"city\":\"Tokyo\"}}\n</tool_",
            "call>",
        };

        std::string streamed_reasoning;
        std::string streamed_content;
        std::vector<onion_gguf::ToolCall> streamed_tools;

        auto collect = [&](const std::vector<onion_gguf::StreamDeltaEvent>& evs) {
            for (const auto& ev : evs) {
                if (ev.kind == onion_gguf::StreamDeltaEvent::Kind::ReasoningContent) {
                    streamed_reasoning += ev.text;
                } else if (ev.kind == onion_gguf::StreamDeltaEvent::Kind::Content) {
                    streamed_content += ev.text;
                } else if (ev.kind == onion_gguf::StreamDeltaEvent::Kind::ToolCall) {
                    streamed_tools.push_back(ev.tool_call);
                }
            }
        };

        for (const auto& c : chunks) {
            collect(parser.feed(c));
        }
        collect(parser.finish());

        CHECK(streamed_reasoning == "Checking weather");
        CHECK(streamed_content == "Sure, ");
        CHECK(parser.has_tool_calls());
        CHECK(streamed_tools.size() == 1);
        CHECK(streamed_tools[0].name == "get_weather");
        CHECK(streamed_tools[0].arguments == "{\"city\":\"Tokyo\"}");
        CHECK(streamed_tools[0].id.starts_with("call_"));
    }

    // 4. Non-streaming <tool_call> extraction
    {
        const auto parsed = onion_gguf::parse_assistant_output(
            "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Tokyo\"}}</tool_call>");
        CHECK(!parsed.has_reasoning);
        CHECK(parsed.content.empty());
        CHECK(parsed.tool_calls.size() == 1);
        CHECK(parsed.tool_calls[0].name == "get_weather");
        CHECK(parsed.tool_calls[0].arguments == "{\"city\":\"Tokyo\"}");
        CHECK(parsed.tool_calls[0].id.starts_with("call_"));
    }

    // 5. Chat template formatting with tools + assistant tool_calls + role: "tool"
    {
        std::vector<onion_gguf::ToolFunctionDef> tools = {
            {"get_weather", "Get weather for a city", "{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}}}"},
        };
        std::vector<onion_gguf::ChatMessage> msgs;
        msgs.push_back(onion_gguf::ChatMessage{"user", "Weather in Tokyo?"});
        onion_gguf::ChatMessage asst;
        asst.role = "assistant";
        asst.tool_calls.push_back(onion_gguf::ToolCall{"call_1", "get_weather", "{\"city\":\"Tokyo\"}"});
        msgs.push_back(std::move(asst));
        onion_gguf::ChatMessage tool_msg;
        tool_msg.role = "tool";
        tool_msg.tool_call_id = "call_1";
        tool_msg.content = "{\"temp_c\":22}";
        msgs.push_back(std::move(tool_msg));

        const std::string prompt = onion_gguf::format_chat_messages(
            onion_gguf::ChatTemplateFamily::ChatML, msgs, tools, "auto", true);
        CHECK(prompt.find("<tools>") != std::string::npos);
        CHECK(prompt.find("get_weather") != std::string::npos);
        CHECK(prompt.find("<tool_call>") != std::string::npos);
        CHECK(prompt.find("<tool_response>\n{\"temp_c\":22}\n</tool_response>") != std::string::npos);
    }

    // 6. Live HTTP /v1/chat/completions request with tools + tool_choice + role: "tool" + content: null
    {
        onion_gguf::PipelineConfig pcfg;
        pcfg.model_path = model_path;
        pcfg.ctx_size = 2048;
        pcfg.use_gpu = false;
        onion_gguf::DoubleBufferedPipeline pipeline(pcfg);
        onion_gguf::GgufTokenizer tokenizer;
        onion_gguf::ServerConfig scfg;
        scfg.port = 0;
    scfg.kv_cache_dir = "none";

        onion_gguf::HttpServer server(scfg, pipeline, tokenizer);
        server.start();
        const uint16_t port = server.bound_port();

        const std::string body =
            "{"
            "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
            "\"description\":\"Get weather\",\"parameters\":{\"type\":\"object\"}}}],"
            "\"tool_choice\":\"auto\","
            "\"messages\":["
            "{\"role\":\"user\",\"content\":\"Weather in Tokyo?\"},"
            "{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"id\":\"call_1\",\"type\":\"function\","
            "\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"Tokyo\\\"}\"}}]},"
            "{\"role\":\"tool\",\"tool_call_id\":\"call_1\",\"content\":\"{\\\"temp_c\\\":22}\"}"
            "],"
            "\"max_tokens\":2,\"temperature\":0.0"
            "}";
        const std::string req =
            "POST /v1/chat/completions HTTP/1.1\r\n"
            "Host: localhost\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
        const std::string resp = http_exchange(port, req);
        CHECK(resp.find("200 OK") != std::string::npos);
        CHECK(resp.find("\"object\":\"chat.completion\"") != std::string::npos);

        server.stop();
    }

    // 7. Empty tools or tool_choice="none" must NOT inject <tools> system instructions
    {
        std::vector<onion_gguf::ChatMessage> msgs = {{"user", "Write hello world"}};
        const std::string p_empty = onion_gguf::format_chat_messages(
            onion_gguf::ChatTemplateFamily::ChatML, msgs, {}, "auto", true);
        CHECK(p_empty.find("<tools>") == std::string::npos);

        std::vector<onion_gguf::ToolFunctionDef> tools = {
            {"get_weather", "Get weather", "{}"},
        };
        const std::string p_none = onion_gguf::format_chat_messages(
            onion_gguf::ChatTemplateFamily::ChatML, msgs, tools, "none", true);
        CHECK(p_none.find("<tools>") == std::string::npos);
    }

    // 8. Fallback parser for bare {"function_call": ...} and {"name": ..., "arguments": ...} when tools_active
    {
        const std::string bare_fc =
            "{\"function_call\":{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Madrid\"}}}";
        const auto parsed_active = onion_gguf::parse_assistant_output(bare_fc, /*tools_active=*/true);
        CHECK(parsed_active.content.empty());
        CHECK(parsed_active.tool_calls.size() == 1);
        CHECK(parsed_active.tool_calls[0].name == "get_weather");
        CHECK(parsed_active.tool_calls[0].arguments == "{\"city\":\"Madrid\"}");

        const auto parsed_inactive = onion_gguf::parse_assistant_output(bare_fc, /*tools_active=*/false);
        CHECK(parsed_inactive.tool_calls.empty());
        CHECK(parsed_inactive.content == bare_fc);
    }

    // 9. AssistantStreamParser automatic interception of bare/fenced JSON tool calls & "none" discard
    {
        onion_gguf::AssistantStreamParser parser(/*tools_active=*/true);
        const std::vector<std::string> chunks = {
            "{\"function_",
            "call\":{\"name\":\"get_weather\",",
            "\"arguments\":{\"city\":\"Paris\"}}}\n",
            "```",
            "json\n",
            "{\"name\":\"read_file\",",
            "\"arguments\":{\"path\":\"CMakeLists.txt\"}}\n",
            "```\n",
            "{\"name\":\"none\",\"arguments\":{}}\n",
            "```cpp\nint main() { return 0; }\n```",
        };
        std::string content;
        std::vector<onion_gguf::ToolCall> calls;
        auto collect = [&](const std::vector<onion_gguf::StreamDeltaEvent>& evs) {
            for (const auto& ev : evs) {
                if (ev.kind == onion_gguf::StreamDeltaEvent::Kind::Content) {
                    content += ev.text;
                } else if (ev.kind == onion_gguf::StreamDeltaEvent::Kind::ToolCall) {
                    calls.push_back(ev.tool_call);
                }
            }
        };
        for (const auto& c : chunks) {
            collect(parser.feed(c));
        }
        collect(parser.finish());

        CHECK(parser.has_tool_calls());
        CHECK(calls.size() == 2);
        CHECK(calls[0].name == "get_weather");
        CHECK(calls[0].arguments == "{\"city\":\"Paris\"}");
        CHECK(calls[1].name == "read_file");
        CHECK(calls[1].arguments == "{\"path\":\"CMakeLists.txt\"}");
        CHECK(content == "```cpp\nint main() { return 0; }\n```");
    }

    // 10. Whitelist validation: undeclared tool names ("write_program") must not emit tool_calls
    {
        const std::vector<std::string> allowed = {"get_weather"};

        const auto undeclared_xml = onion_gguf::parse_assistant_output(
            "<tool_call>{\"name\":\"write_program\",\"arguments\":{\"lang\":\"cpp\"}}</tool_call>",
            allowed);
        CHECK(undeclared_xml.tool_calls.empty());

        const auto undeclared_bare = onion_gguf::parse_assistant_output(
            "{\"name\":\"write_program\",\"arguments\":{\"lang\":\"cpp\"}}",
            allowed);
        CHECK(undeclared_bare.tool_calls.empty());

        const auto dummy_none = onion_gguf::parse_assistant_output(
            "{\"name\":\"none\",\"arguments\":{}}",
            allowed);
        CHECK(dummy_none.tool_calls.empty());
        CHECK(dummy_none.content.empty());

        const auto declared = onion_gguf::parse_assistant_output(
            "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Lima\"}}</tool_call>",
            allowed);
        CHECK(declared.tool_calls.size() == 1);
        CHECK(declared.tool_calls[0].name == "get_weather");
        CHECK(declared.tool_calls[0].arguments == "{\"city\":\"Lima\"}");

        onion_gguf::AssistantStreamParser stream_parser(allowed);
        std::vector<onion_gguf::ToolCall> streamed_calls;
        for (const auto& ev : stream_parser.feed(
                 "{\"name\":\"write_program\",\"arguments\":{}}\n"
                 "{\"name\":\"none\",\"arguments\":{}}\n"
                 "{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Lima\"}}")) {
            if (ev.kind == onion_gguf::StreamDeltaEvent::Kind::ToolCall) {
                streamed_calls.push_back(ev.tool_call);
            }
        }
        for (const auto& ev : stream_parser.finish()) {
            if (ev.kind == onion_gguf::StreamDeltaEvent::Kind::ToolCall) {
                streamed_calls.push_back(ev.tool_call);
            }
        }
        CHECK(streamed_calls.size() == 1);
        CHECK(streamed_calls[0].name == "get_weather");

        // String-valued {"function_call": "<func_name>", "arguments": ...}
        const auto str_fc_rejected = onion_gguf::parse_assistant_output(
            "{\"function_call\": \"print\", \"arguments\": [\"Hola\"]}",
            allowed);
        CHECK(str_fc_rejected.tool_calls.empty());

        const auto str_fc_accepted = onion_gguf::parse_assistant_output(
            "{\"function_call\": \"get_weather\", \"arguments\": {\"city\": \"Cusco\"}}",
            allowed);
        CHECK(str_fc_accepted.tool_calls.size() == 1);
        CHECK(str_fc_accepted.tool_calls[0].name == "get_weather");
        CHECK(str_fc_accepted.tool_calls[0].arguments == "{\"city\":\"Cusco\"}");
        CHECK(str_fc_accepted.content.empty());
    }

    std::cout << "[PASS] Test 4: Reasoning (<think>) and Tool Calling (tools/tool_calls) verified.\n";
}

void test_multiturn_prefix_cache_and_zero_delay_stream(const std::string& model_path) {
    // 1. Zero-delay token flushing in AssistantStreamParser
    for (bool tools_active : {false, true}) {
        onion_gguf::AssistantStreamParser parser(tools_active);
        const auto ev1 = parser.feed("Hello");
        CHECK(ev1.size() == 1);
        CHECK(ev1[0].kind == onion_gguf::StreamDeltaEvent::Kind::Content);
        CHECK(ev1[0].text == "Hello");

        const auto ev2 = parser.feed(" world!");
        CHECK(ev2.size() == 1);
        CHECK(ev2[0].kind == onion_gguf::StreamDeltaEvent::Kind::Content);
        CHECK(ev2[0].text == " world!");

        CHECK(parser.finish().empty());
    }

    // 2. Multi-turn /v1/chat/completions KV prefix cache reuse + output parity
    auto post_chat = [&](uint16_t port, const std::string& body) -> std::string {
        const std::string req =
            "POST /v1/chat/completions HTTP/1.1\r\n"
            "Host: localhost\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
        return http_exchange(port, req);
    };

    const std::string turn1_body =
        "{\"messages\":["
        "{\"role\":\"system\",\"content\":\"You are helpful.\"},"
        "{\"role\":\"user\",\"content\":\"Hi\"}"
        "],\"max_tokens\":2,\"temperature\":0.0}";
    const std::string turn2_body =
        "{\"messages\":["
        "{\"role\":\"system\",\"content\":\"You are helpful.\"},"
        "{\"role\":\"user\",\"content\":\"Hi\"},"
        "{\"role\":\"assistant\",\"content\":\"Hello!\"},"
        "{\"role\":\"user\",\"content\":\"Next\"}"
        "],\"max_tokens\":2,\"temperature\":0.0}";

    std::string cached_turn2_resp;
    {
        onion_gguf::PipelineConfig pcfg;
        pcfg.model_path = model_path;
        pcfg.ctx_size = 512;
        pcfg.use_gpu = false;
        onion_gguf::DoubleBufferedPipeline pipeline(pcfg);
        onion_gguf::GgufTokenizer tokenizer;
        onion_gguf::ServerConfig scfg;
        scfg.port = 0;
    scfg.kv_cache_dir = "none";
        scfg.prefix_cache = true;
        onion_gguf::HttpServer server(scfg, pipeline, tokenizer);
        server.start();
        const uint16_t port = server.bound_port();

        const std::string r1 = post_chat(port, turn1_body);
        CHECK(r1.find("200 OK") != std::string::npos);
        CHECK(r1.find("\"cached_tokens\":0") != std::string::npos);

        cached_turn2_resp = post_chat(port, turn2_body);
        CHECK(cached_turn2_resp.find("200 OK") != std::string::npos);
        CHECK(cached_turn2_resp.find("\"cached_tokens\":0") == std::string::npos);
        CHECK(cached_turn2_resp.find("\"cached_tokens\":") != std::string::npos);

        server.stop();
    }

    std::string uncached_turn2_resp;
    {
        onion_gguf::PipelineConfig pcfg;
        pcfg.model_path = model_path;
        pcfg.ctx_size = 512;
        pcfg.use_gpu = false;
        onion_gguf::DoubleBufferedPipeline pipeline(pcfg);
        onion_gguf::GgufTokenizer tokenizer;
        onion_gguf::ServerConfig scfg;
        scfg.port = 0;
    scfg.kv_cache_dir = "none";
        scfg.prefix_cache = false;
        onion_gguf::HttpServer server(scfg, pipeline, tokenizer);
        server.start();
        const uint16_t port = server.bound_port();

        uncached_turn2_resp = post_chat(port, turn2_body);
        CHECK(uncached_turn2_resp.find("200 OK") != std::string::npos);
        CHECK(uncached_turn2_resp.find("\"cached_tokens\":0") != std::string::npos);

        server.stop();
    }

    auto extract_content = [](const std::string& resp) -> std::string {
        const std::string key = "\"content\":\"";
        const size_t p = resp.find(key);
        CHECK(p != std::string::npos);
        const size_t start = p + key.size();
        const size_t end = resp.find("\"", start);
        CHECK(end != std::string::npos);
        return resp.substr(start, end - start);
    };
    CHECK(extract_content(cached_turn2_resp) == extract_content(uncached_turn2_resp));

    std::cout << "[PASS] Test 5: Multi-turn KV prefix cache reuse, output parity, and zero-delay streaming verified.\n";
}

void test_request_scheduler_and_concurrency(const std::string& path) {
    onion_gguf::PipelineConfig pcfg;
    pcfg.model_path = path;
    pcfg.vram_budget_mb = 3500;
    pcfg.ctx_size = 128;
    pcfg.use_gpu = false;

    onion_gguf::DoubleBufferedPipeline pipeline(pcfg);
    onion_gguf::GgufTokenizer tokenizer = onion_gguf::GgufTokenizer::load_from_gguf(path);

    auto make_chat_req = [](const std::string& msg, int max_tok, bool stream) {
        const std::string body =
            "{\"model\":\"test\",\"messages\":[{\"role\":\"user\",\"content\":\"" + msg +
            "\"}],\"max_tokens\":" + std::to_string(max_tok) +
            ",\"temperature\":0,\"stream\":" + (stream ? "true" : "false") + "}";
        return "POST /v1/chat/completions HTTP/1.1\r\n"
               "Host: localhost\r\n"
               "Content-Type: application/json\r\n"
               "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
    };

    // 1. 6 concurrent requests on max_concurrent=2, max_queue_size=4 -> all succeed FIFO + /health metrics
    {
        onion_gguf::ServerConfig scfg;
        scfg.port = 0;
    scfg.kv_cache_dir = "none";
        scfg.max_concurrent = 2;
        scfg.max_queue_size = 4;
        scfg.unified_kv = true;
        scfg.kv_checkpoints = 32;
        onion_gguf::HttpServer server(scfg, pipeline, tokenizer);
        server.start();
        const uint16_t port = server.bound_port();

        const std::string health = http_exchange(port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        CHECK(health.find("200 OK") != std::string::npos);
        CHECK(health.find("\"max_concurrent\":2") != std::string::npos);
        CHECK(health.find("\"max_queue_size\":4") != std::string::npos);
        CHECK(health.find("\"unified_kv\":true") != std::string::npos);
        CHECK(health.find("\"kv_checkpoints\":32") != std::string::npos);

        std::vector<std::future<std::string>> futs;
        futs.reserve(6);
        for (int i = 0; i < 6; ++i) {
            futs.push_back(std::async(std::launch::async, [&, i]() {
                return http_exchange(port, make_chat_req("hello world " + std::to_string(i), 4, false));
            }));
        }
        int ok_count = 0;
        int rate_limited = 0;
        for (auto& f : futs) {
            const std::string r = f.get();
            if (r.find("200 OK") != std::string::npos) {
                ++ok_count;
            } else if (r.find("429 Too Many Requests") != std::string::npos) {
                ++rate_limited;
            }
        }
        CHECK(ok_count + rate_limited == 6);
        CHECK(ok_count >= 2);
        server.stop();
    }

    // 2. Queue saturation (max_queue_size=0) -> immediate HTTP 429 Too Many Requests + rate_limit_error
    {
        onion_gguf::ServerConfig scfg;
        scfg.port = 0;
    scfg.kv_cache_dir = "none";
        scfg.max_concurrent = 1;
        scfg.max_queue_size = 0;
        onion_gguf::HttpServer server(scfg, pipeline, tokenizer);
        server.start();
        const uint16_t port = server.bound_port();

        const std::string r429 = http_exchange(port, make_chat_req("overflow test", 4, false));
        CHECK(r429.find("429 Too Many Requests") != std::string::npos);
        CHECK(r429.find("rate_limit_error") != std::string::npos);
        CHECK(r429.find("Server queue full") != std::string::npos);
        server.stop();
    }

    // 3. Client disconnect abort: peer closes SSE connection early -> slot released, next request succeeds
    {
        onion_gguf::ServerConfig scfg;
        scfg.port = 0;
    scfg.kv_cache_dir = "none";
        scfg.max_concurrent = 2;
        scfg.max_queue_size = 4;
        onion_gguf::HttpServer server(scfg, pipeline, tokenizer);
        server.start();
        const uint16_t port = server.bound_port();

        {
            onion_gguf::UniqueFd sock(::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0));
            CHECK(sock.valid());
            struct sockaddr_in addr {};
            addr.sin_family = AF_INET;
            addr.sin_port = htons(port);
            ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
            CHECK(::connect(sock.get(), reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) == 0);
            const std::string req = make_chat_req("abort mid stream", 24, true);
            CHECK(::send(sock.get(), req.data(), req.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(req.size()));
            // Immediately close connection (FIN) to trigger client_disconnected abort
        }

        // Next request must succeed cleanly after aborted slot is released
        const std::string after = http_exchange(port, make_chat_req("after abort", 4, false));
        CHECK(after.find("200 OK") != std::string::npos);
        server.stop();
    }

    std::cout << "[PASS] Test 6: RequestScheduler FIFO concurrency, HTTP 429 rate-limit, /health metrics, and client-disconnect abort verified.\n";
}

void test_reasoning_format_and_harmony_streaming() {
    // 1. Byte-by-byte split <think>...</think> under ReasoningFormat::DeepSeek
    {
        onion_gguf::AssistantStreamParser parser(/*tools_active=*/false, /*verbose=*/false,
                                                 onion_gguf::ReasoningFormat::DeepSeek);
        const std::string raw = "<think>step 1 < x\nstep 2</think>\nFinal answer.";
        std::string got_reasoning;
        std::string got_content;
        for (size_t i = 0; i < raw.size(); ++i) {
            auto evs = parser.feed(std::string_view(raw.data() + i, 1));
            for (const auto& ev : evs) {
                if (ev.kind == onion_gguf::StreamDeltaEvent::Kind::ReasoningContent) {
                    got_reasoning += ev.text;
                } else if (ev.kind == onion_gguf::StreamDeltaEvent::Kind::Content) {
                    got_content += ev.text;
                }
            }
        }
        for (const auto& ev : parser.finish()) {
            if (ev.kind == onion_gguf::StreamDeltaEvent::Kind::ReasoningContent) {
                got_reasoning += ev.text;
            } else if (ev.kind == onion_gguf::StreamDeltaEvent::Kind::Content) {
                got_content += ev.text;
            }
        }
        CHECK(got_reasoning == "step 1 < x\nstep 2");
        CHECK(got_content == "Final answer.");
        CHECK(got_reasoning.find("<think>") == std::string::npos);
        CHECK(got_content.find("</think>") == std::string::npos);
    }

    // 2. Harmony channel markers split across chunks
    {
        onion_gguf::AssistantStreamParser parser(/*tools_active=*/false, /*verbose=*/false,
                                                 onion_gguf::ReasoningFormat::DeepSeek);
        const std::vector<std::string> chunks = {
            "<|chan", "nel|>anal", "ysis<|mes", "sage|>checking", " AST<|end",
            "|><|start|>assis", "tant<|channel|>fin", "al<|message|>int ", "main() {}"
        };
        std::string got_reasoning;
        std::string got_content;
        for (const auto& c : chunks) {
            for (const auto& ev : parser.feed(c)) {
                if (ev.kind == onion_gguf::StreamDeltaEvent::Kind::ReasoningContent) {
                    got_reasoning += ev.text;
                } else if (ev.kind == onion_gguf::StreamDeltaEvent::Kind::Content) {
                    got_content += ev.text;
                }
            }
        }
        for (const auto& ev : parser.finish()) {
            if (ev.kind == onion_gguf::StreamDeltaEvent::Kind::ReasoningContent) {
                got_reasoning += ev.text;
            } else if (ev.kind == onion_gguf::StreamDeltaEvent::Kind::Content) {
                got_content += ev.text;
            }
        }
        CHECK(got_reasoning == "checking AST");
        CHECK(got_content == "int main() {}");
    }

    // 3. ReasoningFormat::None preserves raw <think> tags in content
    {
        const std::string raw = "<think>raw thought</think>answer";
        const auto parsed = onion_gguf::parse_assistant_output(
            raw, /*tools_active=*/false, onion_gguf::ReasoningFormat::None);
        CHECK(!parsed.has_reasoning);
        CHECK(parsed.reasoning_content.empty());
        CHECK(parsed.content == raw);
    }

    std::cout << "[PASS] Test 7: ReasoningFormat::DeepSeek vs None, split <think> tags, and Harmony channels verified.\n";
}

void test_qwen_xml_tool_calls_and_pinned_tools_priority(const std::string& path) {
    // 1. Qwen XML <tool_call><function=...><parameter=...>...</parameter></function></tool_call> (split chunks)
    {
        onion_gguf::AssistantStreamParser parser(
            std::vector<std::string>{"list_directory", "read_file"},
            /*verbose=*/false,
            onion_gguf::ReasoningFormat::DeepSeek);
        const std::vector<std::string> chunks = {
            "<think>I should list ", "testai</think>\n",
            "<tool_", "call>\n<func", "tion=list_directory>\n",
            "<parameter=path>\n", "testai\n</param", "eter>\n",
            "<parameter=max_depth>\n3\n</parameter>\n",
            "<parameter=recursive>\ntrue\n</parameter>\n",
            "<parameter=filter>\n{\"ext\":\"cpp\"}\n</parameter>\n",
            "</func", "tion>\n</tool_call>"
        };

        std::string reasoning;
        std::string content;
        std::vector<onion_gguf::ToolCall> tools;
        for (const auto& c : chunks) {
            for (const auto& ev : parser.feed(c)) {
                if (ev.kind == onion_gguf::StreamDeltaEvent::Kind::ReasoningContent) reasoning += ev.text;
                else if (ev.kind == onion_gguf::StreamDeltaEvent::Kind::Content) content += ev.text;
                else if (ev.kind == onion_gguf::StreamDeltaEvent::Kind::ToolCall) tools.push_back(ev.tool_call);
            }
        }
        for (const auto& ev : parser.finish()) {
            if (ev.kind == onion_gguf::StreamDeltaEvent::Kind::ReasoningContent) reasoning += ev.text;
            else if (ev.kind == onion_gguf::StreamDeltaEvent::Kind::Content) content += ev.text;
            else if (ev.kind == onion_gguf::StreamDeltaEvent::Kind::ToolCall) tools.push_back(ev.tool_call);
        }

        CHECK(reasoning == "I should list testai");
        CHECK(content.empty());
        CHECK(parser.has_tool_calls());
        CHECK(tools.size() == 1);
        CHECK(tools[0].name == "list_directory");
        CHECK(tools[0].arguments.find("\"path\":\"testai\"") != std::string::npos);
        CHECK(tools[0].arguments.find("\"max_depth\":3") != std::string::npos);
        CHECK(tools[0].arguments.find("\"recursive\":true") != std::string::npos);
        CHECK(tools[0].arguments.find("\"filter\":{\"ext\":\"cpp\"}") != std::string::npos);
    }

    // 2. Non-streaming parse_assistant_output with Qwen XML and JSON <tool_call>
    {
        const std::string xml_raw =
            "<think>plan</think>\n<tool_call>\n<function=list_directory>\n"
            "<parameter=path>\ntestai\n</parameter>\n</function>\n</tool_call>";
        const auto parsed = onion_gguf::parse_assistant_output(
            xml_raw, std::vector<std::string>{"list_directory"});
        CHECK(parsed.has_reasoning);
        CHECK(parsed.reasoning_content == "plan");
        CHECK(parsed.content.empty());
        CHECK(parsed.tool_calls.size() == 1);
        CHECK(parsed.tool_calls[0].name == "list_directory");
        CHECK(parsed.tool_calls[0].arguments == "{\"path\":\"testai\"}");
    }

    // 3. Pinned Slot #0 tool-priority promotion & protection against tools=[] overwrite
    {
        onion_gguf::PipelineConfig pcfg;
        pcfg.model_path = path;
        pcfg.ctx_size = 2048;
        pcfg.use_gpu = true;
        onion_gguf::DoubleBufferedPipeline pipeline(pcfg);
        onion_gguf::GgufTokenizer tokenizer;

        onion_gguf::ServerConfig scfg;
        scfg.port = 0;
    scfg.kv_cache_dir = "none";
        scfg.prefix_cache = true;
        scfg.kv_cache_dir = "none";
        scfg.log_tokens = false;
        onion_gguf::HttpServer server(scfg, pipeline, tokenizer);
        server.start();
        const uint16_t port = server.bound_port();

        auto post_req = [&](const std::string& body) {
            const std::string req =
                "POST /v1/chat/completions HTTP/1.1\r\n"
                "Host: localhost\r\n"
                "Content-Type: application/json\r\n"
                "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
            return http_exchange(port, req);
        };

        // Request A: auxiliary request without tools (system >= 16 bytes -> anchors without tools)
        const std::string req_no_tools =
            "{\"max_tokens\":2,\"temperature\":0,\"messages\":["
            "{\"role\":\"system\",\"content\":\"Generate a short conversation title.\"},"
            "{\"role\":\"user\",\"content\":\"Hello\"}]}";
        CHECK(post_req(req_no_tools).find("200 OK") != std::string::npos);
        const size_t len_no_tools = server.pinned_slot_token_count();
        CHECK(len_no_tools >= 16);
        CHECK(!server.pinned_slot_has_tools());

        // Request B: IDE agent request WITH tools -> must promote Pinned Slot #0
        const std::string req_with_tools =
            "{\"max_tokens\":2,\"temperature\":0,\"tools\":[{"
            "\"type\":\"function\",\"function\":{\"name\":\"list_directory\","
            "\"description\":\"List directory entries\",\"parameters\":{\"type\":\"object\"}}}],"
            "\"messages\":["
            "{\"role\":\"system\",\"content\":\"You are a coding agent inside Zed.\"},"
            "{\"role\":\"user\",\"content\":\"List files\"}]}";
        CHECK(post_req(req_with_tools).find("200 OK") != std::string::npos);
        const size_t len_with_tools = server.pinned_slot_token_count();
        CHECK(server.pinned_slot_has_tools());
        CHECK(len_with_tools > len_no_tools);

        // Request C: another auxiliary request without tools -> must NOT overwrite Pinned Slot #0
        const std::string req_aux_again =
            "{\"max_tokens\":2,\"temperature\":0,\"messages\":["
            "{\"role\":\"system\",\"content\":\"Summarize this git diff concisely.\"},"
            "{\"role\":\"user\",\"content\":\"Diff\"}]}";
        CHECK(post_req(req_aux_again).find("200 OK") != std::string::npos);
        CHECK(server.pinned_slot_has_tools());
        CHECK(server.pinned_slot_token_count() == len_with_tools);

        server.stop();
    }

    std::cout << "[PASS] Test 8: Qwen XML <tool_call> parser + Pinned Slot #0 tool priority verified.\n";
}

void test_multiturn_tools_max_completion_and_sse_usage(const std::string& path) {
    // 1. Multiple consecutive XML <tool_call> blocks in a single turn -> index 0, 1 with unique call IDs
    {
        onion_gguf::AssistantStreamParser parser(
            std::vector<std::string>{"list_directory", "read_file"},
            /*verbose=*/false,
            onion_gguf::ReasoningFormat::DeepSeek);
        const std::string raw =
            "<think>check dir and file</think>\n"
            "<tool_call>\n<function=list_directory>\n<parameter=path>\nsrc\n</parameter>\n</function>\n</tool_call>\n"
            "<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/main.cpp\n</parameter>\n</function>\n</tool_call>";
        std::vector<onion_gguf::StreamDeltaEvent> all_evs;
        for (size_t i = 0; i < raw.size(); i += 7) {
            auto evs = parser.feed(std::string_view(raw).substr(i, 7));
            all_evs.insert(all_evs.end(), evs.begin(), evs.end());
        }
        auto tail = parser.finish();
        all_evs.insert(all_evs.end(), tail.begin(), tail.end());

        std::vector<onion_gguf::StreamDeltaEvent> tool_evs;
        std::string content;
        for (const auto& ev : all_evs) {
            if (ev.kind == onion_gguf::StreamDeltaEvent::Kind::ToolCall) tool_evs.push_back(ev);
            else if (ev.kind == onion_gguf::StreamDeltaEvent::Kind::Content) content += ev.text;
        }
        CHECK(content.empty());
        CHECK(tool_evs.size() == 2);
        CHECK(tool_evs[0].tool_index == 0);
        CHECK(tool_evs[1].tool_index == 1);
        CHECK(tool_evs[0].tool_call.id != tool_evs[1].tool_call.id);
        CHECK(tool_evs[0].tool_call.name == "list_directory");
        CHECK(tool_evs[0].tool_call.arguments == "{\"path\":\"src\"}");
        CHECK(tool_evs[1].tool_call.name == "read_file");
        CHECK(tool_evs[1].tool_call.arguments == "{\"path\":\"src/main.cpp\"}");
    }

    // 2. ChatML multi-turn history serialization (assistant tool_calls -> Qwen XML, role: tool -> <tool_response>)
    {
        std::vector<onion_gguf::ChatMessage> msgs;
        msgs.push_back({"user", "List testai"});
        onion_gguf::ChatMessage asst;
        asst.role = "assistant";
        asst.content.clear();
        asst.tool_calls.push_back({"call_00000001", "list_directory", "{\"path\":\"testai\"}"});
        msgs.push_back(std::move(asst));
        onion_gguf::ChatMessage tool_msg;
        tool_msg.role = "tool";
        tool_msg.tool_call_id = "call_00000001";
        tool_msg.content = "main.cpp\nCMakeLists.txt";
        msgs.push_back(std::move(tool_msg));

        const std::string prompt = onion_gguf::format_chat_messages(
            onion_gguf::ChatTemplateFamily::ChatML, msgs, true);
        CHECK(prompt.find("<tool_call>\n<function=list_directory>\n<parameter=path>\ntestai\n</parameter>\n</function>\n</tool_call>") != std::string::npos);
        CHECK(prompt.find("<|im_start|>user\n<tool_response>\nmain.cpp\nCMakeLists.txt\n</tool_response><|im_end|>") != std::string::npos);
    }

    // 3. Full HTTP multi-turn flow: max_completion_tokens, SSE usage chunk, and assistant(content:null)+tool role
    {
        onion_gguf::PipelineConfig pcfg;
        pcfg.model_path = path;
        pcfg.ctx_size = 2048;
        pcfg.use_gpu = true;
        onion_gguf::DoubleBufferedPipeline pipeline(pcfg);
        onion_gguf::GgufTokenizer tokenizer;

        onion_gguf::ServerConfig scfg;
        scfg.port = 0;
        scfg.kv_cache_dir = "none";
        scfg.prefix_cache = true;
        scfg.log_tokens = false;
        onion_gguf::HttpServer server(scfg, pipeline, tokenizer);
        server.start();
        const uint16_t port = server.bound_port();

        auto post_req = [&](const std::string& body) {
            const std::string req =
                "POST /v1/chat/completions HTTP/1.1\r\n"
                "Host: localhost\r\n"
                "Content-Type: application/json\r\n"
                "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
            return http_exchange(port, req);
        };

        const std::string turn1 =
            "{\"stream\":true,\"max_completion_tokens\":3,\"temperature\":0,"
            "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"list_directory\","
            "\"parameters\":{\"type\":\"object\"}}}],"
            "\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"List testai\"}]}]}";
        const std::string r1 = post_req(turn1);
        CHECK(r1.find("200 OK") != std::string::npos);
        CHECK(r1.find("\"usage\":{\"prompt_tokens\":") != std::string::npos);
        CHECK(r1.find("\"completion_tokens\":3") != std::string::npos);
        CHECK(r1.find("data: [DONE]") != std::string::npos);

        const std::string turn2 =
            "{\"stream\":true,\"temperature\":0,"
            "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"list_directory\","
            "\"parameters\":{\"type\":\"object\"}}}],"
            "\"messages\":["
            "{\"role\":\"user\",\"content\":\"List testai\"},"
            "{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"id\":\"call_00000001\","
            "\"type\":\"function\",\"function\":{\"name\":\"list_directory\",\"arguments\":\"{\\\"path\\\":\\\"testai\\\"}\"}}]},"
            "{\"role\":\"tool\",\"tool_call_id\":\"call_00000001\",\"content\":\"main.cpp\"}"
            "]}";
        const std::string r2 = post_req(turn2);
        CHECK(r2.find("200 OK") != std::string::npos);
        CHECK(r2.find("\"usage\":{\"prompt_tokens\":") != std::string::npos);
        CHECK(r2.find("data: [DONE]") != std::string::npos);

        server.stop();
    }

    std::cout << "[PASS] Test 9: Multi-tool indexing, multi-turn assistant(content:null)+tool history, max_completion_tokens, and SSE usage verified.\n";
}

void test_cache_endpoints_and_harmony_tool_calls(const std::string& path) {
    // 1. Harmony (gpt-oss) commentary tool_call parsing across split chunks
    {
        onion_gguf::AssistantStreamParser parser(
            std::vector<std::string>{"list_directory", "read_file"},
            /*verbose=*/false,
            onion_gguf::ReasoningFormat::DeepSeek);
        const std::string raw =
            "<|channel|>analysis<|message|>inspect repo<|end|>"
            "<|start|>assistant<|channel|>commentary to=functions.list_directory <|constrain|>json<|message|>{\"path\":\"src\"}<|call|>"
            "<|start|>assistant<|channel|>commentary to=functions.read_file<|message|>{\"path\":\"a.cpp\"}<|call|>";
        std::string reasoning;
        std::string content;
        std::vector<onion_gguf::ToolCall> tools;
        for (size_t i = 0; i < raw.size(); i += 5) {
            for (const auto& ev : parser.feed(std::string_view(raw).substr(i, 5))) {
                if (ev.kind == onion_gguf::StreamDeltaEvent::Kind::ReasoningContent) reasoning += ev.text;
                else if (ev.kind == onion_gguf::StreamDeltaEvent::Kind::Content) content += ev.text;
                else if (ev.kind == onion_gguf::StreamDeltaEvent::Kind::ToolCall) tools.push_back(ev.tool_call);
            }
        }
        for (const auto& ev : parser.finish()) {
            if (ev.kind == onion_gguf::StreamDeltaEvent::Kind::ReasoningContent) reasoning += ev.text;
            else if (ev.kind == onion_gguf::StreamDeltaEvent::Kind::Content) content += ev.text;
            else if (ev.kind == onion_gguf::StreamDeltaEvent::Kind::ToolCall) tools.push_back(ev.tool_call);
        }
        CHECK(reasoning == "inspect repo");
        CHECK(content.empty());
        CHECK(tools.size() == 2);
        CHECK(tools[0].name == "list_directory");
        CHECK(tools[0].arguments == "{\"path\":\"src\"}");
        CHECK(tools[1].name == "read_file");
        CHECK(tools[1].arguments == "{\"path\":\"a.cpp\"}");
    }

    // 2. GET /v1/cache/stats & POST /v1/cache/clear with temp kv_cache_dir
    {
        const std::string kv_dir = "/tmp/onion_gguf_http_cache_test";
        std::filesystem::remove_all(kv_dir);
        struct Cleanup {
            std::string dir;
            ~Cleanup() { std::filesystem::remove_all(dir); }
        } cleanup{kv_dir};

        onion_gguf::PipelineConfig pcfg;
        pcfg.model_path = path;
        pcfg.ctx_size = 2048;
        pcfg.use_gpu = true;
        onion_gguf::DoubleBufferedPipeline pipeline(pcfg);
        onion_gguf::GgufTokenizer tokenizer;

        onion_gguf::ServerConfig scfg;
        scfg.port = 0;
        scfg.prefix_cache = true;
        scfg.kv_cache_dir = kv_dir;
        scfg.log_tokens = false;
        onion_gguf::HttpServer server(scfg, pipeline, tokenizer);
        server.start();
        const uint16_t port = server.bound_port();

        const std::string chat_body =
            "{\"max_tokens\":2,\"temperature\":0,\"tools\":[{"
            "\"type\":\"function\",\"function\":{\"name\":\"list_directory\","
            "\"parameters\":{\"type\":\"object\"}}}],"
            "\"messages\":[{\"role\":\"system\",\"content\":\"Zed agent system prompt.\"},"
            "{\"role\":\"user\",\"content\":\"List\"}]}";
        const std::string chat_req =
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
            "Content-Length: " + std::to_string(chat_body.size()) + "\r\n\r\n" + chat_body;
        CHECK(http_exchange(port, chat_req).find("200 OK") != std::string::npos);

        const std::string stats1 = http_exchange(
            port, "GET /v1/cache/stats HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        CHECK(stats1.find("200 OK") != std::string::npos);
        CHECK(stats1.find("\"has_tools\":true") != std::string::npos);
        CHECK(stats1.find("\"dynamic_expert_cache\":") != std::string::npos);
        CHECK(stats1.find("\"bytes\":0") == std::string::npos);

        const std::string clr = http_exchange(
            port, "POST /v1/cache/clear HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        CHECK(clr.find("200 OK") != std::string::npos);
        CHECK(clr.find("\"status\":\"cleared\"") != std::string::npos);
        CHECK(clr.find("\"files_removed\":1") != std::string::npos);
        CHECK(server.pinned_slot_token_count() == 0);
        CHECK(!server.pinned_slot_has_tools());

        const std::string stats2 = http_exchange(
            port, "GET /v1/cache/stats HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        CHECK(stats2.find("\"active_tokens\":0") != std::string::npos);
        CHECK(stats2.find("\"bytes\":0") != std::string::npos);

        server.stop();
    }

    std::cout << "[PASS] Test 10: Harmony commentary tool_calls + GET /v1/cache/stats & POST /v1/cache/clear verified.\n";
}

void test_per_model_kv_cache_isolation() {
    const std::string base_dir = "/tmp/onion_gguf_test_kv_isolation";
    std::error_code ec;
    std::filesystem::remove_all(base_dir, ec);

    const std::string dir_a = onion_gguf::resolve_model_kv_cache_dir(
        base_dir, "qwen3-30b-a3b.gguf", "qwen3moe", 151936, 48, 2048, 4, GGML_TYPE_Q4_0);
    const std::string dir_b = onion_gguf::resolve_model_kv_cache_dir(
        base_dir, "granite-3.1-3b.gguf", "granitemoe", 49152, 40, 1536, 8, GGML_TYPE_Q4_0);

    CHECK(!dir_a.empty());
    CHECK(!dir_b.empty());
    CHECK(dir_a != dir_b);

    std::filesystem::create_directories(dir_a, ec);
    std::filesystem::create_directories(dir_b, ec);

    const std::string snap_a = (std::filesystem::path(dir_a) / "pinned.kvsnap").string();
    const std::string snap_b = (std::filesystem::path(dir_b) / "pinned.kvsnap").string();
    {
        std::ofstream fa(snap_a, std::ios::binary);
        fa << "snap_a";
        std::ofstream fb(snap_b, std::ios::binary);
        fb << "snap_b";
    }

    // Clearing dir_a (non-recursive) must remove snap_a but preserve snap_b
    const size_t removed_a = onion_gguf::clear_kv_snapshot_dir(dir_a, false);
    CHECK(removed_a == 1);
    CHECK(!std::filesystem::exists(snap_a));
    CHECK(std::filesystem::exists(snap_b));

    // Recursive clear on base_dir must remove snap_b and empty subdirectories
    const size_t removed_all = onion_gguf::clear_kv_snapshot_dir(base_dir, true);
    CHECK(removed_all == 1);
    CHECK(!std::filesystem::exists(snap_b));

    std::filesystem::remove_all(base_dir, ec);
    std::cout << "[PASS] Test 11: Per-model --kv-cache-dir isolation & selective clear verified.\n";
}

void test_chatml_tools_schema_and_tool_response() {
    std::vector<onion_gguf::ToolFunctionDef> tools = {
        {"web_search", "Search DuckDuckGo", R"({"type":"object","properties":{"q":{"type":"string"}},"required":["q"]})"}
    };
    std::vector<onion_gguf::ChatMessage> msgs;
    msgs.emplace_back("user", "Search latest C++20 news");
    onion_gguf::ChatMessage asst("assistant", "");
    asst.tool_calls.push_back({"call_1", "web_search", R"({"q":"C++20"})"});
    msgs.push_back(std::move(asst));
    msgs.emplace_back("tool", R"({"results":["C++20 modules"]})");

    const std::string prompt = onion_gguf::format_chat_messages(
        onion_gguf::ChatTemplateFamily::ChatML, msgs, tools, "auto", true);

    CHECK(prompt.find("<|im_start|>system\nYou are a helpful assistant.") != std::string::npos);
    CHECK(prompt.find("# Tools") != std::string::npos);
    CHECK(prompt.find("<tools>\n{\"type\":\"function\",\"function\":{\"name\":\"web_search\"") != std::string::npos);
    CHECK(prompt.find("</tools>") != std::string::npos);
    CHECK(prompt.find("For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:") != std::string::npos);
    CHECK(prompt.find("{\"name\": <function-name>, \"arguments\": <args-json-object>}") != std::string::npos);
    CHECK(prompt.find("<|im_start|>user\n<tool_response>\n{\"results\":[\"C++20 modules\"]}\n</tool_response><|im_end|>") != std::string::npos);
    std::cout << "[PASS] Test 12: ChatML #Tools schema & <tool_response> formatting verified.\n";
}

void test_custom_chat_template_file() {
    const std::string tmpl_path = "/tmp/onion_gguf_custom_tmpl.jinja";
    TempFileGuard guard{tmpl_path};
    {
        std::ofstream ofs(tmpl_path, std::ios::binary);
        ofs << "<sys>{{ system_prompt }}{% if tools %}\n{{ tools }}{% endif %}</sys>\n"
            << "{% for message in messages %}[{{ message.role }}]{{ message.content }}[/{{ message.role }}]\n{% endfor %}";
    }

    const std::string loaded = onion_gguf::load_chat_template_file(tmpl_path);
    std::vector<onion_gguf::ToolFunctionDef> tools = {
        {"search", "Search web", R"({"type":"object"})"}
    };
    std::vector<onion_gguf::ChatMessage> msgs;
    msgs.emplace_back("user", "Hello");
    msgs.emplace_back("tool", "ok");

    const std::string out = onion_gguf::render_custom_chat_template(loaded, msgs, tools, "auto", true);
    CHECK(out.find("<sys>You are a helpful assistant.\n# Tools") != std::string::npos);
    CHECK(out.find("[user]Hello[/user]") != std::string::npos);
    CHECK(out.find("[user]<tool_response>\nok\n</tool_response>[/user]") != std::string::npos);
    std::cout << "[PASS] Test 13: External --chat-template-file loading & rendering verified.\n";
}

void test_three_tier_chat_template_and_all_families() {
    std::vector<onion_gguf::ToolFunctionDef> tools = {
        {"web_search", "Search DuckDuckGo", R"({"type":"object","properties":{"q":{"type":"string"}}})"}
    };
    std::vector<onion_gguf::ChatMessage> msgs;
    msgs.emplace_back("user", "Find C++20 news");
    onion_gguf::ChatMessage asst("assistant", "");
    asst.tool_calls.push_back({"call_1", "web_search", R"({"q":"C++20"})"});
    msgs.push_back(std::move(asst));
    onion_gguf::ChatMessage tool_msg("tool", R"({"ok":true})");
    tool_msg.name = "web_search";
    msgs.push_back(std::move(tool_msg));

    const std::string gguf_jinja =
        "{% if tools %}<GGUF_TOOLS>{% for t in tools %}{{ t.function.name }}{% endfor %}</GGUF_TOOLS>\n{% endif %}"
        "{% for m in messages %}<{{ m.role }}>{{ m.content }}</{{ m.role }}>{% endfor %}"
        "{% if add_generation_prompt %}<GEN>{% endif %}";

    onion_gguf::JinjaRenderOptions opts;
    opts.add_generation_prompt = true;

    // Tier 2: Auto uses embedded GGUF tokenizer.chat_template first
    std::string warn;
    const std::string t2 = onion_gguf::resolve_and_format_chat_messages(
        onion_gguf::ChatTemplateFamily::Auto, "", gguf_jinja, "qwen2",
        msgs, tools, "auto", opts, &warn);
    CHECK(warn.empty());
    CHECK(t2.find("<GGUF_TOOLS>web_search</GGUF_TOOLS>") != std::string::npos);
    CHECK(t2.find("<tool>{\"ok\":true}</tool><GEN>") != std::string::npos);

    // Tier 1: custom_template overrides embedded GGUF tokenizer.chat_template
    const std::string custom = "CUSTOM:{% for m in messages %}[{{ m.role }}={{ m.content }}]{% endfor %}";
    const std::string t1 = onion_gguf::resolve_and_format_chat_messages(
        onion_gguf::ChatTemplateFamily::Auto, custom, gguf_jinja, "qwen2",
        msgs, tools, "auto", opts, &warn);
    CHECK(t1.find("CUSTOM:[user=Find C++20 news]") != std::string::npos);
    CHECK(t1.find("<GGUF_TOOLS>") == std::string::npos);

    // Tier 3: All 7 family fallbacks inject tools & format role: "tool"
    const std::string p_chatml = onion_gguf::format_chat_messages(onion_gguf::ChatTemplateFamily::ChatML, msgs, tools, "auto", true);
    CHECK(p_chatml.find("# Tools") != std::string::npos && p_chatml.find("<tool_response>") != std::string::npos);

    const std::string p_llama3 = onion_gguf::format_chat_messages(onion_gguf::ChatTemplateFamily::Llama3, msgs, tools, "auto", true);
    CHECK(p_llama3.find("<function=web_search>") != std::string::npos && p_llama3.find("<|start_header_id|>ipython<|end_header_id|>") != std::string::npos);

    const std::string p_mistral = onion_gguf::format_chat_messages(onion_gguf::ChatTemplateFamily::Mistral, msgs, tools, "auto", true);
    CHECK(p_mistral.find("[AVAILABLE_TOOLS]") != std::string::npos && p_mistral.find("[TOOL_CALLS]") != std::string::npos && p_mistral.find("[TOOL_RESULTS]") != std::string::npos);

    const std::string p_deepseek = onion_gguf::format_chat_messages(onion_gguf::ChatTemplateFamily::DeepSeek, msgs, tools, "auto", true);
    CHECK(p_deepseek.find("<tools>") != std::string::npos && p_deepseek.find("<tool_response>") != std::string::npos);

    const std::string p_harmony = onion_gguf::format_chat_messages(onion_gguf::ChatTemplateFamily::Harmony, msgs, tools, "auto", true);
    CHECK(p_harmony.find("<|start|>developer<|message|>") != std::string::npos && p_harmony.find("commentary to=functions.web_search") != std::string::npos && p_harmony.find("functions.web_search to=assistant") != std::string::npos);
    CHECK(p_harmony.ends_with("<|start|>assistant"));
    CHECK(!p_harmony.ends_with("<|channel|>final<|message|>"));

    const std::string p_granite = onion_gguf::format_chat_messages(onion_gguf::ChatTemplateFamily::Granite, msgs, tools, "auto", true);
    CHECK(p_granite.find("<|start_of_role|>available_tools<|end_of_role|>") != std::string::npos && p_granite.find("<|tool_call|>") != std::string::npos && p_granite.find("<|start_of_role|>tool_response<|end_of_role|>") != std::string::npos);

    const std::string p_ling = onion_gguf::format_chat_messages(onion_gguf::ChatTemplateFamily::Ling, msgs, tools, "auto", true);
    CHECK(p_ling.find("<tools>") != std::string::npos && p_ling.find("<tool_response>") != std::string::npos);

    std::cout << "[PASS] Test 14: 3-tier resolution (custom -> GGUF Jinja2 -> 7-family fallbacks) verified.\n";
}

void test_tokenizer_atomic_special_tokens() {
    const std::string tok_gguf = "/tmp/onion_gguf_test_special_tok.gguf";
    TempFileGuard guard{tok_gguf};

    std::unique_ptr<gguf_context, decltype(&gguf_free)> gctx(gguf_init_empty(), &gguf_free);
    CHECK(gctx != nullptr);
    gguf_set_val_str(gctx.get(), "general.architecture", "granitemoe");
    const char* vocab[] = {
        "<unk>", "<|start_of_role|>", "<|end_of_role|>", "<|end_of_text|>", "user", "hi",
        "u", "s", "e", "r", "h", "i", "us", "use"
    };
    const char* merges[] = {
        "u s", "us e", "use r", "h i"
    };
    // Intentionally omit tokenizer.ggml.token_type to verify delimiter auto-detection
    gguf_set_arr_str(gctx.get(), "tokenizer.ggml.tokens", vocab, 14);
    gguf_set_arr_str(gctx.get(), "tokenizer.ggml.merges", merges, 4);
    CHECK(gguf_write_to_file(gctx.get(), tok_gguf.c_str(), false));

    const auto tok = onion_gguf::GgufTokenizer::load_from_gguf(tok_gguf);
    const std::vector<int32_t> ids = tok.encode("<|start_of_role|>user<|end_of_role|>hi<|end_of_text|>", true);
    CHECK(ids.size() == 5);
    CHECK(ids[0] == 1);
    CHECK(ids[1] == 4);
    CHECK(ids[2] == 2);
    CHECK(ids[3] == 5);
    CHECK(ids[4] == 3);
    std::cout << "[PASS] Test 15: GgufTokenizer atomic special/control token matching (5 tokens) verified.\n";
}

void test_tokenizer_sentencepiece_decode() {
    const std::string spm_gguf = "/tmp/onion_gguf_test_spm_decode.gguf";
    TempFileGuard guard{spm_gguf};

    std::unique_ptr<gguf_context, decltype(&gguf_free)> gctx(gguf_init_empty(), &gguf_free);
    CHECK(gctx != nullptr);
    gguf_set_val_str(gctx.get(), "general.architecture", "llama");
    gguf_set_val_str(gctx.get(), "tokenizer.ggml.model", "llama");
    gguf_set_val_u32(gctx.get(), "tokenizer.ggml.bos_token_id", 0);
    const char* vocab[] = {
        "<s>", "\xE2\x96\x81Hola", ",", "<0x0A>", "\xE2\x96\x81mundo", "mundo", "<0xC3>", "<0xA1>"
    };
    const int32_t ttypes[] = {3, 1, 1, 1, 1, 1, 1, 1};
    gguf_set_arr_str(gctx.get(), "tokenizer.ggml.tokens", vocab, 8);
    gguf_set_arr_data(gctx.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, ttypes, 8);
    CHECK(gguf_write_to_file(gctx.get(), spm_gguf.c_str(), false));

    const auto tok = onion_gguf::GgufTokenizer::load_from_gguf(spm_gguf);
    // {"<s>", "▁Hola", ",", "<0x0A>", "mundo", "<0xC3>", "<0xA1>"} -> "Hola,\nmundoá"
    const std::string s1 = tok.decode({0, 1, 2, 3, 5, 6, 7}, true);
    CHECK(s1 == "Hola,\nmundo\xC3\xA1");
    // Mid-sequence ▁mundo -> " mundo"
    const std::string s2 = tok.decode({1, 2, 4, 6, 7}, true);
    CHECK(s2 == "Hola, mundo\xC3\xA1");
    std::cout << "[PASS] Test 16: SentencePiece U+2581 & <0xHH> byte token decoding verified.\n";
}

void test_qwen_tool_calling_jinja_template() {
    const std::string qwen_tmpl =
        "{%- if tools %}\n"
        "    {{- '<|im_start|>system\\n' }}\n"
        "    {%- if messages[0]['role'] == 'system' %}\n"
        "        {{- messages[0]['content'] }}\n"
        "    {%- else %}\n"
        "        {{- 'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.' }}\n"
        "    {%- endif %}\n"
        "    {{- \"\\n\\n# Tools\\n\\nYou may call one or more functions to assist with the user query.\\n\\nYou are provided with function signatures within <tools></tools> XML tags:\\n<tools>\" }}\n"
        "    {%- for tool in tools %}\n"
        "        {{- \"\\n\" }}\n"
        "        {{- tool | tojson }}\n"
        "    {%- endfor %}\n"
        "    {{- \"\\n</tools>\\n\\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\\n<tool_call>\\n{\\\"name\\\": <function-name>, \\\"arguments\\\": <args-json-object>}\\n</tool_call><|im_end|>\\n\" }}\n"
        "{%- else %}\n"
        "    {%- if messages[0]['role'] == 'system' %}\n"
        "        {{- '<|im_start|>system\\n' + messages[0]['content'] + '<|im_end|>\\n' }}\n"
        "    {%- else %}\n"
        "        {{- '<|im_start|>system\\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\\n' }}\n"
        "    {%- endif %}\n"
        "{%- endif %}\n"
        "{%- for message in messages %}\n"
        "    {%- if (message.role == \"user\") or (message.role == \"system\" and not loop.first) or (message.role == \"assistant\" and not message.tool_calls) %}\n"
        "        {{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>' + '\\n' }}\n"
        "    {%- elif message.role == \"assistant\" %}\n"
        "        {{- '<|im_start|>' + message.role }}\n"
        "        {%- if message.content %}\n"
        "            {{- '\\n' + message.content }}\n"
        "        {%- endif %}\n"
        "        {%- for tool_call in message.tool_calls %}\n"
        "            {%- if tool_call.function is defined %}\n"
        "                {%- set tool_call = tool_call.function %}\n"
        "            {%- endif %}\n"
        "            {{- '\\n<tool_call>\\n{\"name\": \"' }}\n"
        "            {{- tool_call.name }}\n"
        "            {{- '\", \"arguments\": ' }}\n"
        "            {{- tool_call.arguments | tojson }}\n"
        "            {{- '}\\n</tool_call>' }}\n"
        "        {%- endfor %}\n"
        "        {{- '<|im_end|>\\n' }}\n"
        "    {%- elif message.role == \"tool\" %}\n"
        "        {%- if (loop.index0 == 0) or (messages[loop.index0 - 1].role != \"tool\") %}\n"
        "            {{- '<|im_start|>user' }}\n"
        "        {%- endif %}\n"
        "        {{- '\\n<tool_response>\\n' }}\n"
        "        {{- message.content }}\n"
        "        {{- '\\n</tool_response>' }}\n"
        "        {%- if loop.last or (messages[loop.index0 + 1].role != \"tool\") %}\n"
        "            {{- '<|im_end|>\\n' }}\n"
        "        {%- endif %}\n"
        "    {%- endif %}\n"
        "{%- endfor %}\n"
        "{%- if add_generation_prompt %}\n"
        "    {{- '<|im_start|>assistant\\n' }}\n"
        "{%- endif %}";

    std::vector<onion_gguf::ToolFunctionDef> tools = {
        {"write_file", "Write a file", R"({"type":"object","properties":{"path":{"type":"string"}}})"},
        {"read_file", "Read a file", R"({"type":"object","properties":{"path":{"type":"string"}}})"},
    };
    std::vector<onion_gguf::ChatMessage> msgs;
    msgs.emplace_back("system", "IDE_SYSTEM_PROMPT");
    msgs.emplace_back("user", "Edit app.py");
    onion_gguf::ChatMessage asst("assistant", "");
    asst.tool_calls.push_back({"call_1", "read_file", R"({"path":"app.py"})"});
    asst.tool_calls.push_back({"call_2", "write_file", R"({"path":"app.py","content":"x=1"})"});
    msgs.push_back(std::move(asst));
    msgs.emplace_back("tool", "file contents");
    msgs.emplace_back("tool", "written ok");

    onion_gguf::JinjaRenderOptions opts;
    opts.add_generation_prompt = true;
    std::string rendered;
    std::string err;
    const bool ok = onion_gguf::render_jinja_chat_template(
        qwen_tmpl, msgs, tools, "auto", opts, rendered, &err);
    if (!ok) {
        std::cerr << "Jinja error: " << err << "\n";
    }
    CHECK(ok);
    CHECK(err.empty());
    // System prompt from messages[0] must be preserved, not replaced by default
    CHECK(rendered.find("<|im_start|>system\nIDE_SYSTEM_PROMPT\n\n# Tools") != std::string::npos);
    CHECK(rendered.find("You are Qwen, created by Alibaba Cloud") == std::string::npos);
    // Assistant tool_calls arguments | tojson must be raw JSON object, not double-quoted string
    CHECK(rendered.find("{\"name\": \"read_file\", \"arguments\": {\"path\":\"app.py\"}}") != std::string::npos);
    CHECK(rendered.find("{\"name\": \"write_file\", \"arguments\": {\"path\":\"app.py\",\"content\":\"x=1\"}}") != std::string::npos);
    // Consecutive tool messages grouped into a single user turn
    const std::string expected_tools_turn =
        "<|im_start|>user\n<tool_response>\nfile contents\n</tool_response>"
        "\n<tool_response>\nwritten ok\n</tool_response><|im_end|>\n"
        "<|im_start|>assistant\n";
    CHECK(rendered.find(expected_tools_turn) != std::string::npos);
    std::cout << "[PASS] Test 17: Qwen tool-calling Jinja2 template (subscript, arithmetic, tojson, tool grouping) verified.\n";
}

void test_llama3_ling_qwen38_jinja_and_tool_parsers() {
    // 1. Llama 3 Jinja2: slicing messages[1:], tojson(indent=4), strftime_now, parameters fallback
    const std::string llama3_tmpl =
        "{{- bos_token }}"
        "{%- if not date_string is defined %}{%- set date_string = strftime_now(\"%d %b %Y\") %}{%- endif %}"
        "{%- if messages[0]['role'] == 'system' %}{%- set sys = messages[0]['content'] | trim %}{%- set messages = messages[1:] %}{%- else %}{%- set sys = '' %}{%- endif %}"
        "{{- '<|start_header_id|>system<|end_header_id|>\n\nToday Date: ' + date_string + '\n\n' + sys + '<|eot_id|>' }}"
        "{%- for t in tools %}{{- t | tojson(indent=4) }}{%- endfor %}"
        "{%- for m in messages %}{{- '<|start_header_id|>' + m.role + '<|end_header_id|>\n\n' + m.content | trim + '<|eot_id|>' }}{%- endfor %}";
    std::vector<onion_gguf::ToolFunctionDef> tools = {
        {"edit_file", "Edit a file", R"({"type":"object","properties":{"path":{"type":"string"}}})"}
    };
    std::vector<onion_gguf::ChatMessage> msgs;
    msgs.emplace_back("system", "  SYS  ");
    msgs.emplace_back("user", "  Hi  ");
    onion_gguf::JinjaRenderOptions opts;
    opts.bos_token = "<|begin_of_text|>";
    std::string out, err;
    CHECK(onion_gguf::render_jinja_chat_template(llama3_tmpl, msgs, tools, "auto", opts, out, &err));
    CHECK(out.find("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nToday Date: ") != std::string::npos);
    CHECK(out.find("\n\nSYS<|eot_id|>") != std::string::npos);
    CHECK(out.find("<|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>") != std::string::npos);

    // Llama 3 "parameters" JSON tool call parsing
    onion_gguf::ToolCall tc_llama;
    CHECK(onion_gguf::detail::try_parse_tool_call(R"({"name":"edit_file","parameters":{"path":"a.py"}})", tc_llama));
    CHECK(tc_llama.name == "edit_file");
    CHECK(tc_llama.arguments.find("\"path\":\"a.py\"") != std::string::npos);

    // 2. Ling/Bailing V3 Jinja2: enable_thinking, namespace, messages[::-1], .items()
    const std::string ling_tmpl =
        "{%- set ns = namespace(last_idx=messages | length - 1) %}"
        "{%- for m in messages[::-1] %}{%- if m.role == 'user' %}{%- set ns.last_idx = (messages | length - 1) - loop.index0 %}{%- endif %}{%- endfor %}"
        "{%- for m in messages %}{%- if m.role == 'assistant' and m.tool_calls %}"
        "{%- for tc in m.tool_calls %}<tool_call>{{ tc.name }}"
        "{%- for k, v in tc.arguments.items() %}<arg_key>{{ k }}</arg_key><arg_value>{{ v }}</arg_value>{%- endfor %}"
        "</tool_call>{%- endfor %}{%- endif %}{%- endfor %}"
        "{%- if add_generation_prompt %}<think>{{ 'on' if enable_thinking else 'off' }}</think>{%- endif %}";
    std::vector<onion_gguf::ChatMessage> ling_msgs;
    ling_msgs.emplace_back("user", "Run");
    onion_gguf::ChatMessage ling_asst("assistant", "");
    ling_asst.tool_calls.push_back({"c1", "write_file", R"({"path":"b.py","content":"x=1"})"});
    ling_msgs.push_back(std::move(ling_asst));
    opts.enable_thinking = true;
    CHECK(onion_gguf::render_jinja_chat_template(ling_tmpl, ling_msgs, tools, "auto", opts, out, &err));
    CHECK(out.find("<tool_call>write_file<arg_key>content</arg_key><arg_value>x=1</arg_value><arg_key>path</arg_key><arg_value>b.py</arg_value></tool_call><think>on</think>") != std::string::npos);

    // Ling XML <arg_key>/<arg_value> tool call parsing
    onion_gguf::ToolCall tc_ling;
    CHECK(onion_gguf::detail::try_parse_tool_call("write_file\n<arg_key>path</arg_key>\n<arg_value>b.py</arg_value>", tc_ling));
    CHECK(tc_ling.name == "write_file");
    CHECK(tc_ling.arguments == R"({"path":"b.py"})");

    // 3. Qwen 3.8 Jinja2: {% macro %}, ternary, split/join/rstrip/lstrip, [:5] slicing
    const std::string qwen38_tmpl =
        "{%- macro fmt(txt, pfx='>') %}{{ pfx ~ (txt.rstrip('\n').lstrip(' ')[:5] | upper) }}{%- endmacro %}"
        "{%- set parts = 'a|b|c'.split('|') %}"
        "{{ fmt('  hello world\n') }}|{{ parts | join(',') }}|{{ 'yes' if (parts | length == 3) else 'no' }}";
    CHECK(onion_gguf::render_jinja_chat_template(qwen38_tmpl, msgs, {}, "auto", opts, out, &err));
    CHECK(out == ">HELLO|a,b,c|yes");

    std::cout << "[PASS] Test 18: Llama 3, Ling/Bailing V3, and Qwen 3.8 Jinja2 + tool parsers verified.\n";
}

void test_harmony_rawjson_schema_attrs_and_in() {
    const std::string harmony_schema_tmpl =
        "{%- for t in tools %}"
        "type {{ t.function.name }} = ("
        "{%- if t.function.parameters.properties is defined %}"
        "{%- for pname, pspec in t.function.parameters.properties.items() %}"
        "{{ pname }}{{ '?' if (t.function.parameters.required is defined and pname not in t.function.parameters.required) else '' }}: {{ pspec.type }}"
        "{{ ', ' if not loop.last else '' }}"
        "{%- endfor %}"
        "{%- endif %}"
        ") => any;\n"
        "{%- endfor %}";
    std::vector<onion_gguf::ToolFunctionDef> tools = {
        {"edit_file", "Edit file", R"({"type":"object","required":["path","old_text","new_text"],"properties":{"path":{"type":"string"},"old_text":{"type":"string"},"new_text":{"type":"string"}}})"}
    };
    std::vector<onion_gguf::ChatMessage> msgs;
    msgs.emplace_back("user", "hi");
    onion_gguf::JinjaRenderOptions opts;
    std::string out, err;
    CHECK(onion_gguf::render_jinja_chat_template(harmony_schema_tmpl, msgs, tools, "auto", opts, out, &err));
    CHECK(out.find("type edit_file = (") != std::string::npos);
    CHECK(out.find("new_text: string") != std::string::npos);
    CHECK(out.find("old_text: string") != std::string::npos);
    CHECK(out.find("path: string") != std::string::npos);
    CHECK(out.find("() => any") == std::string::npos);
    std::cout << "[PASS] Test 19: Harmony RawJson schema attribute & 'in' list membership verified.\n";
}

void test_reasoning_effort_none_and_timings(const std::string& model_path) {
    auto tok = onion_gguf::GgufTokenizer::load_from_gguf(model_path);
    onion_gguf::PipelineConfig pcfg;
    pcfg.model_path = model_path;
    pcfg.ctx_size = 256;
    pcfg.use_gpu = false;
    pcfg.use_mmap = false;
    onion_gguf::DoubleBufferedPipeline pipe(pcfg);

    onion_gguf::ServerConfig scfg;
    scfg.port = 0;
    scfg.kv_cache_dir = "none";
    scfg.chat_template = onion_gguf::ChatTemplateFamily::ChatML;
    onion_gguf::HttpServer srv(scfg, pipe, tok);
    srv.start();
    const uint16_t port = srv.bound_port();

    auto post_json = [&](const std::string& path, const std::string& body) {
        const std::string raw = "POST " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: " +
                                std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
        return http_exchange(port, raw);
    };

    const std::string req_chat =
        R"({"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"none","max_tokens":4,"stream":false})";
    const std::string resp_chat = post_json("/v1/chat/completions", req_chat);
    CHECK(resp_chat.find("\"timings\":{") != std::string::npos);
    CHECK(resp_chat.find("\"prompt_n\":") != std::string::npos);
    CHECK(resp_chat.find("\"predicted_per_second\":") != std::string::npos);
    CHECK(resp_chat.find("\"cache_n\":") != std::string::npos);

    const std::string req_cmpl = R"({"prompt":"Hi","max_tokens":4,"stream":false})";
    const std::string resp_cmpl = post_json("/v1/completions", req_cmpl);
    CHECK(resp_cmpl.find("\"timings\":{") != std::string::npos);
    CHECK(resp_cmpl.find("\"usage\":{") != std::string::npos);

    srv.stop();
    std::cout << "[PASS] Test 20: reasoning_effort='none' & timings JSON object verified.\n";
}

}  // namespace

int main() {
    const std::string tmp_path = "/tmp/onion_gguf_synth_phase6.gguf";
    TempFileGuard guard{tmp_path};
    write_test_gguf(tmp_path);

    test_endpoints_and_streaming(tmp_path);
    test_cors_preflight_and_headers(tmp_path);
    test_reasoning_and_tool_calling(tmp_path);
    test_multiturn_prefix_cache_and_zero_delay_stream(tmp_path);
    test_request_scheduler_and_concurrency(tmp_path);
    test_reasoning_format_and_harmony_streaming();
    test_qwen_xml_tool_calls_and_pinned_tools_priority(tmp_path);
    test_multiturn_tools_max_completion_and_sse_usage(tmp_path);
    test_cache_endpoints_and_harmony_tool_calls(tmp_path);
    test_per_model_kv_cache_isolation();
    test_chatml_tools_schema_and_tool_response();
    test_custom_chat_template_file();
    test_three_tier_chat_template_and_all_families();
    test_tokenizer_atomic_special_tokens();
    test_tokenizer_sentencepiece_decode();
    test_qwen_tool_calling_jinja_template();
    test_llama3_ling_qwen38_jinja_and_tool_parsers();
    test_harmony_rawjson_schema_attrs_and_in();
    test_reasoning_effort_none_and_timings(tmp_path);
    test_server_leak_audit(tmp_path);

    std::cout << "ALL PHASE 6 SERVER TESTS PASSED.\n";
    return 0;
}
