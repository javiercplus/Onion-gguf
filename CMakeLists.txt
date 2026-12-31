cmake_minimum_required(VERSION 3.20)
project(onion_gguf LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Vulkan QUIET)
find_program(GLSLC_EXECUTABLE glslc)
if(Vulkan_FOUND AND GLSLC_EXECUTABLE)
    set(ONION_GGUF_VULKAN_DEFAULT ON)
else()
    set(ONION_GGUF_VULKAN_DEFAULT OFF)
endif()

option(ONION_GGUF_SANITIZERS "Enable AddressSanitizer, LeakSanitizer, and UndefinedBehaviorSanitizer" OFF)
option(ONION_GGUF_CUDA "Enable NVIDIA CUDA backend via ggml-cuda" OFF)
option(ONION_GGUF_VULKAN "Enable GGML Vulkan backend" ${ONION_GGUF_VULKAN_DEFAULT})

if(ONION_GGUF_CUDA)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
        set(CMAKE_CUDA_ARCHITECTURES "75" CACHE STRING "Target CUDA architectures (default: Turing sm_75)" FORCE)
    endif()
    find_package(CUDAToolkit REQUIRED)
    message(STATUS "onion-gguf: CUDA architectures = ${CMAKE_CUDA_ARCHITECTURES}")
endif()

# Configure ggml options before add_subdirectory
set(BUILD_SHARED_LIBS OFF CACHE BOOL "Build ggml as static library" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "Disable -march=native for portable builds" FORCE)
set(GGML_CUDA ${ONION_GGUF_CUDA} CACHE BOOL "GGML CUDA" FORCE)
if(ONION_GGUF_CUDA)
    set(GGML_CUDA_F16 ON CACHE BOOL "Enable FP16 CUDA Tensor Core kernels (Turing sm_75+)" FORCE)
endif()
set(GGML_VULKAN ${ONION_GGUF_VULKAN} CACHE BOOL "GGML Vulkan" FORCE)

if(ONION_GGUF_SANITIZERS)
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -g)
    add_link_options(-fsanitize=address,undefined)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml/CMakeLists.txt")
    set(ONION_GGUF_GGML_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml")
elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../llama.cpp/ggml/CMakeLists.txt")
    set(ONION_GGUF_GGML_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../llama.cpp/ggml")
else()
    message(FATAL_ERROR "ggml not found in third_party/ggml or ../llama.cpp/ggml")
endif()
add_subdirectory(${ONION_GGUF_GGML_DIR} ${CMAKE_BINARY_DIR}/ggml)

find_path(LIBURING_INCLUDE_DIR liburing.h)
find_library(LIBURING_LIBRARY uring)

add_library(onion_gguf STATIC
    src/gguf/gguf_parser.cpp
    src/core/hardware_probe.cpp
    src/memory/io_uring_reader_liburing.cpp
    src/memory/io_uring_reader_raw.cpp
    src/memory/memory_pool.cpp
    src/memory/vram_ring_buffer.cpp
    src/memory/vram_layer_cache.cpp
    src/memory/expert_tier_cache.cpp
    src/memory/expert_tier_cache_rebalance.cpp
    src/memory/expert_tier_cache_freq_map.cpp
    src/memory/kv_cache.cpp
    src/memory/kv_snapshot.cpp
    src/memory/kv_cache_dir.cpp
    src/memory/recurrent_state.cpp
    src/vision/mmproj_loader.cpp
    src/vision/image_preprocess.cpp
    src/vision/vision_encoder.cpp
    src/architectures/moe_router.cpp
    src/runtime/sampler.cpp
    src/chat/chat_template.cpp
    src/chat/chat_template_format.cpp
    src/chat/chat_template_custom.cpp
    src/chat/chat_template_jinja_builtins.cpp
    src/chat/chat_template_jinja_eval.cpp
    src/chat/chat_template_jinja_exec.cpp
    src/gguf/tokenizer.cpp
    src/architectures/attention_gqa.cpp
    src/architectures/attention_gqa_batch.cpp
    src/architectures/attention_ssm.cpp
    src/architectures/moe_common.cpp
    src/architectures/dense_layer.cpp
    src/architectures/moe_layer_attention.cpp
    src/architectures/moe_layer_ffn.cpp
    src/architectures/moe_layer_batch.cpp
    src/architectures/moe_layer_batch_experts.cpp
    src/architectures/moe_shared_batch.cpp
    src/architectures/moe_expert_batched.cpp
    src/architectures/qwen4exp_deltanet.cpp
    src/architectures/qwen4exp_ffn.cpp
    src/architectures/qwen4exp_batch.cpp
    src/architectures/qwen4exp_batch_experts.cpp
    src/architectures/qwen4exp_ple.cpp
    src/runtime/pipeline_support.cpp
    src/runtime/backend_select.cpp
    src/runtime/pipeline_ctor.cpp
    src/runtime/pipeline_io.cpp
    src/runtime/pipeline_embed.cpp
    src/runtime/pipeline_logits.cpp
    src/runtime/pipeline_static_decode.cpp
    src/runtime/pipeline_decode.cpp
    src/runtime/pipeline_experts.cpp
    src/runtime/speculative.cpp
    src/runtime/model_bundle.cpp
    src/server/http_stream_feed.cpp
    src/server/http_stream_parser.cpp
    src/server/http_lifecycle.cpp
    src/server/http_scheduler.cpp
    src/server/http_endpoints.cpp
    src/server/http_completions.cpp
    src/server/http_chat_parse.cpp
    src/server/http_chat.cpp
    src/server/http_chat_prefill.cpp
    src/tools/tool_registry.cpp
    src/tools/mcp_client.cpp
    src/tools/tool_call_parser.cpp
)

target_include_directories(onion_gguf
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${ONION_GGUF_GGML_DIR}/include
    PRIVATE
        ${ONION_GGUF_GGML_DIR}/examples
)

target_link_libraries(onion_gguf
    PUBLIC
        ggml
        pthread
)

if(LIBURING_INCLUDE_DIR AND LIBURING_LIBRARY)
    target_compile_definitions(onion_gguf PUBLIC ONION_GGUF_HAVE_LIBURING=1)
    target_include_directories(onion_gguf PRIVATE ${LIBURING_INCLUDE_DIR})
    target_link_libraries(onion_gguf PUBLIC ${LIBURING_LIBRARY})
    message(STATUS "onion-gguf: using liburing (${LIBURING_LIBRARY})")
else()
    target_compile_definitions(onion_gguf PUBLIC ONION_GGUF_HAVE_LIBURING=0)
    message(STATUS "onion-gguf: liburing.h not found; using raw Linux io_uring syscalls")
endif()

if(ONION_GGUF_CUDA)
    target_compile_definitions(onion_gguf PUBLIC
        ONION_GGUF_HAS_CUDA=1
        ONION_GGUF_USE_CUDA=1
    )
    if(TARGET ggml-cuda)
        target_link_libraries(onion_gguf PUBLIC ggml-cuda)
    endif()
    target_link_libraries(onion_gguf PUBLIC CUDA::cudart)
    message(STATUS "onion-gguf: CUDA backend ENABLED (arch=${CMAKE_CUDA_ARCHITECTURES})")
endif()

if(ONION_GGUF_VULKAN)
    target_compile_definitions(onion_gguf PUBLIC
        ONION_GGUF_HAS_VULKAN=1
        ONION_GGUF_USE_VULKAN=1
    )
    message(STATUS "onion-gguf: Vulkan backend ENABLED")
endif()

target_compile_options(onion_gguf PRIVATE -Wall -Wextra -Wpedantic)

enable_testing()

add_executable(test_phase1_phase2 tests/test_phase1_phase2.cpp)
target_link_libraries(test_phase1_phase2 PRIVATE onion_gguf)
target_compile_options(test_phase1_phase2 PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME phase1_phase2 COMMAND test_phase1_phase2)

add_executable(test_phase3_moe tests/test_phase3_moe.cpp)
target_link_libraries(test_phase3_moe PRIVATE onion_gguf)
target_compile_options(test_phase3_moe PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME phase3_moe COMMAND test_phase3_moe)

add_executable(test_phase5_generation tests/test_phase5_generation.cpp)
target_link_libraries(test_phase5_generation PRIVATE onion_gguf)
target_compile_options(test_phase5_generation PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME phase5_generation COMMAND test_phase5_generation)

add_executable(test_phase6_server tests/test_phase6_server.cpp)
target_link_libraries(test_phase6_server PRIVATE onion_gguf)
target_compile_options(test_phase6_server PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME phase6_server COMMAND test_phase6_server)

add_executable(test_phase7_prefix_cache tests/test_phase7_prefix_cache.cpp)
target_link_libraries(test_phase7_prefix_cache PRIVATE onion_gguf)
target_compile_options(test_phase7_prefix_cache PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME phase7_prefix_cache COMMAND test_phase7_prefix_cache)

add_executable(test_phase8_speculative tests/test_phase8_speculative.cpp)
target_link_libraries(test_phase8_speculative PRIVATE onion_gguf)
target_compile_options(test_phase8_speculative PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME phase8_speculative COMMAND test_phase8_speculative)

add_executable(test_phase9_qwen4exp tests/test_phase9_qwen4exp.cpp)
target_link_libraries(test_phase9_qwen4exp PRIVATE onion_gguf)
target_compile_options(test_phase9_qwen4exp PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME phase9_qwen4exp COMMAND test_phase9_qwen4exp)

add_executable(test_phase10_gpt_oss tests/test_phase10_gpt_oss.cpp)
target_link_libraries(test_phase10_gpt_oss PRIVATE onion_gguf)
target_compile_options(test_phase10_gpt_oss PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME phase10_gpt_oss COMMAND test_phase10_gpt_oss)

add_executable(test_phase11_ling_granite tests/test_phase11_ling_granite.cpp)
target_link_libraries(test_phase11_ling_granite PRIVATE onion_gguf)
target_compile_options(test_phase11_ling_granite PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME phase11_ling_granite COMMAND test_phase11_ling_granite)

add_executable(test_phase12_qwen25 tests/test_phase12_qwen25.cpp)
target_link_libraries(test_phase12_qwen25 PRIVATE onion_gguf)
target_compile_options(test_phase12_qwen25 PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME phase12_qwen25 COMMAND test_phase12_qwen25)

add_executable(test_phase13_mmap_hybrid_bailing3 tests/test_phase13_mmap_hybrid_bailing3.cpp)
target_link_libraries(test_phase13_mmap_hybrid_bailing3 PRIVATE onion_gguf)
target_compile_options(test_phase13_mmap_hybrid_bailing3 PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME phase13_mmap_hybrid_bailing3 COMMAND test_phase13_mmap_hybrid_bailing3)

add_executable(test_phase14_multimodal tests/test_phase14_multimodal.cpp)
target_link_libraries(test_phase14_multimodal PRIVATE onion_gguf)
target_compile_options(test_phase14_multimodal PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME phase14_multimodal COMMAND test_phase14_multimodal)

add_executable(test_agent_tools tests/test_agent_tools.cpp)
target_link_libraries(test_agent_tools PRIVATE onion_gguf)
target_compile_options(test_agent_tools PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME agent_tools COMMAND test_agent_tools)

add_executable(test_agent_mcp tests/test_agent_mcp.cpp)
target_link_libraries(test_agent_mcp PRIVATE onion_gguf)
target_compile_options(test_agent_mcp PRIVATE -Wall -Wextra -Wpedantic)
target_compile_definitions(test_agent_mcp PRIVATE ONION_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
add_test(NAME agent_mcp COMMAND test_agent_mcp)

add_executable(onion-gguf-cli
    src/cli/cli_main.cpp
    src/cli/cli_config.cpp
    src/cli/cli_options.cpp
    src/cli/cli_synthetic.cpp
    src/cli/cli_server.cpp
    src/cli/cli_chat.cpp
    src/cli/cli_agent.cpp
    src/cli/cli_generate.cpp
)
target_link_libraries(onion-gguf-cli PRIVATE onion_gguf)
target_compile_options(onion-gguf-cli PRIVATE -Wall -Wextra -Wpedantic)

add_custom_command(TARGET onion-gguf-cli POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E create_symlink
            $<TARGET_FILE_NAME:onion-gguf-cli>
            $<TARGET_FILE_DIR:onion-gguf-cli>/onion-gguf-server
    COMMENT "Creating onion-gguf-server symlink"
)
