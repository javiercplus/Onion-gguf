cmake_minimum_required(VERSION 3.20)
project(gguf_stream LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Vulkan QUIET)
find_program(GLSLC_EXECUTABLE glslc)
if(Vulkan_FOUND AND GLSLC_EXECUTABLE)
    set(GGUF_STREAM_VULKAN_DEFAULT ON)
else()
    set(GGUF_STREAM_VULKAN_DEFAULT OFF)
endif()

option(GGUF_STREAM_SANITIZERS "Enable AddressSanitizer, LeakSanitizer, and UndefinedBehaviorSanitizer" OFF)
option(GGUF_STREAM_CUDA "Enable GGML CUDA backend" OFF)
option(GGUF_STREAM_VULKAN "Enable GGML Vulkan backend" ${GGUF_STREAM_VULKAN_DEFAULT})

# Configure ggml options before add_subdirectory
set(BUILD_SHARED_LIBS OFF CACHE BOOL "Build ggml as static library" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "Disable -march=native for portable builds" FORCE)
set(GGML_CUDA ${GGUF_STREAM_CUDA} CACHE BOOL "GGML CUDA" FORCE)
set(GGML_VULKAN ${GGUF_STREAM_VULKAN} CACHE BOOL "GGML Vulkan" FORCE)

if(GGUF_STREAM_SANITIZERS)
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -g)
    add_link_options(-fsanitize=address,undefined)
endif()

add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../llama.cpp/ggml ${CMAKE_BINARY_DIR}/ggml)

find_path(LIBURING_INCLUDE_DIR liburing.h)
find_library(LIBURING_LIBRARY uring)

add_library(gguf_stream STATIC
    src/gguf_parser.cpp
    src/io_uring_reader.cpp
    src/memory_pool.cpp
    src/vram_ring_buffer.cpp
    src/vram_layer_cache.cpp
    src/kv_cache.cpp
    src/moe_router.cpp
    src/tokenizer.cpp
    src/pipeline.cpp
)

target_include_directories(gguf_stream
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/../llama.cpp/ggml/include
)

target_link_libraries(gguf_stream
    PUBLIC
        ggml
        pthread
)

if(LIBURING_INCLUDE_DIR AND LIBURING_LIBRARY)
    target_compile_definitions(gguf_stream PUBLIC GGUF_STREAM_HAVE_LIBURING=1)
    target_include_directories(gguf_stream PRIVATE ${LIBURING_INCLUDE_DIR})
    target_link_libraries(gguf_stream PUBLIC ${LIBURING_LIBRARY})
    message(STATUS "gguf-stream: using liburing (${LIBURING_LIBRARY})")
else()
    target_compile_definitions(gguf_stream PUBLIC GGUF_STREAM_HAVE_LIBURING=0)
    message(STATUS "gguf-stream: liburing.h not found; using raw Linux io_uring syscalls")
endif()

if(GGUF_STREAM_CUDA)
    target_compile_definitions(gguf_stream PUBLIC GGUF_STREAM_USE_CUDA=1)
endif()

if(GGUF_STREAM_VULKAN)
    target_compile_definitions(gguf_stream PUBLIC GGUF_STREAM_USE_VULKAN=1)
    message(STATUS "gguf-stream: Vulkan backend ENABLED")
endif()

target_compile_options(gguf_stream PRIVATE -Wall -Wextra -Wpedantic)

enable_testing()

add_executable(test_phase1_phase2 tests/test_phase1_phase2.cpp)
target_link_libraries(test_phase1_phase2 PRIVATE gguf_stream)
target_compile_options(test_phase1_phase2 PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME phase1_phase2 COMMAND test_phase1_phase2)

add_executable(test_phase3_moe tests/test_phase3_moe.cpp)
target_link_libraries(test_phase3_moe PRIVATE gguf_stream)
target_compile_options(test_phase3_moe PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME phase3_moe COMMAND test_phase3_moe)

add_executable(test_phase5_generation tests/test_phase5_generation.cpp)
target_link_libraries(test_phase5_generation PRIVATE gguf_stream)
target_compile_options(test_phase5_generation PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME phase5_generation COMMAND test_phase5_generation)

add_executable(gguf-stream-cli src/cli_main.cpp)
target_link_libraries(gguf-stream-cli PRIVATE gguf_stream)
target_compile_options(gguf-stream-cli PRIVATE -Wall -Wextra -Wpedantic)
