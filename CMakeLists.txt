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
option(ONION_GGUF_CUDA "Enable GGML CUDA backend" OFF)
option(ONION_GGUF_VULKAN "Enable GGML Vulkan backend" ${ONION_GGUF_VULKAN_DEFAULT})

# Configure ggml options before add_subdirectory
set(BUILD_SHARED_LIBS OFF CACHE BOOL "Build ggml as static library" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "Disable -march=native for portable builds" FORCE)
set(GGML_CUDA ${ONION_GGUF_CUDA} CACHE BOOL "GGML CUDA" FORCE)
set(GGML_VULKAN ${ONION_GGUF_VULKAN} CACHE BOOL "GGML Vulkan" FORCE)

if(ONION_GGUF_SANITIZERS)
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -g)
    add_link_options(-fsanitize=address,undefined)
endif()

add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../llama.cpp/ggml ${CMAKE_BINARY_DIR}/ggml)

find_path(LIBURING_INCLUDE_DIR liburing.h)
find_library(LIBURING_LIBRARY uring)

add_library(onion_gguf STATIC
    src/gguf_parser.cpp
    src/io_uring_reader.cpp
    src/memory_pool.cpp
    src/vram_ring_buffer.cpp
    src/vram_layer_cache.cpp
    src/kv_cache.cpp
    src/moe_router.cpp
    src/tokenizer.cpp
    src/pipeline.cpp
    src/http_server.cpp
)

target_include_directories(onion_gguf
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/../llama.cpp/ggml/include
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
    target_compile_definitions(onion_gguf PUBLIC ONION_GGUF_USE_CUDA=1)
endif()

if(ONION_GGUF_VULKAN)
    target_compile_definitions(onion_gguf PUBLIC ONION_GGUF_USE_VULKAN=1)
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

add_executable(onion-gguf-cli src/cli_main.cpp)
target_link_libraries(onion-gguf-cli PRIVATE onion_gguf)
target_compile_options(onion-gguf-cli PRIVATE -Wall -Wextra -Wpedantic)

add_custom_command(TARGET onion-gguf-cli POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E create_symlink
            $<TARGET_FILE_NAME:onion-gguf-cli>
            $<TARGET_FILE_DIR:onion-gguf-cli>/onion-gguf-server
    COMMENT "Creating onion-gguf-server symlink"
)
