cmake_minimum_required(VERSION 3.24)

# Standalone Radeon Pro VII (gfx906) sidecar project.
# Strictly isolated from megaslot-serve (gfx1100): ZERO rocBLAS / hipBLAS / hipBLASLt / nefon_core!
set(CMAKE_HIP_ARCHITECTURES "gfx906" CACHE STRING "Radeon Pro VII gfx906 target only")
project(megaslot_pro7_sidecar VERSION 0.1.0 LANGUAGES CXX HIP)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)

find_package(hip CONFIG REQUIRED)
find_package(Threads REQUIRED)

add_executable(megaslot-pro7-sidecar
    pro7_sidecar_main.cpp
    pro7_dsa_kernels_gfx906.cu
)
set_source_files_properties(pro7_dsa_kernels_gfx906.cu PROPERTIES LANGUAGE HIP)
target_include_directories(megaslot-pro7-sidecar PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(megaslot-pro7-sidecar PRIVATE
    "$<$<COMPILE_LANGUAGE:CXX>:-O3;-Wall;-Wextra;-Werror>"
    "$<$<COMPILE_LANGUAGE:HIP>:-O3;-Wall;-Wextra;-Werror;--offload-arch=gfx906>"
)
target_link_libraries(megaslot-pro7-sidecar PRIVATE hip::host Threads::Threads rt)

option(PRO7_BUILD_EP2 "Compile experimental EP2 launchers (no automatic dispatch)" OFF)
if(PRO7_BUILD_EP2)
    set_source_files_properties(pro7_ep2_kernels_gfx906.cu PROPERTIES LANGUAGE HIP)
    target_sources(megaslot-pro7-sidecar PRIVATE pro7_ep2_kernels_gfx906.cu)
endif()

option(PRO7_BUILD_CPU_TESTS "Build standalone C++20 CPU unit tests (0% GPU)" OFF)
if(PRO7_BUILD_CPU_TESTS)
    add_executable(test_pro7_sidecar_cpu test_pro7_sidecar_cpu.cpp)
    target_include_directories(test_pro7_sidecar_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
    )
    target_compile_options(test_pro7_sidecar_cpu PRIVATE -O2 -Wall -Wextra -Werror)
    target_link_libraries(test_pro7_sidecar_cpu PRIVATE Threads::Threads)

    # W121-B: 5L Repo-KV slab (carve-out math, Op 17/18 sub-modes) on the 60-CTA fiber emulator, ASan+UBSan.
    add_executable(test_w121_b_pro7_5l_slab_cpu test_w121_b_pro7_5l_slab_cpu.cpp)
    target_include_directories(test_w121_b_pro7_5l_slab_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
    )
    target_compile_options(test_w121_b_pro7_5l_slab_cpu PRIVATE -O2 -g -Wall -Wextra -Werror
        -fsanitize=address,undefined -fno-omit-frame-pointer
        $<$<CXX_COMPILER_ID:Clang>:-Wno-pass-failed>) # device "#pragma unroll" under the sanitizers
    target_link_options(test_w121_b_pro7_5l_slab_cpu PRIVATE -fsanitize=address,undefined)
    target_link_libraries(test_w121_b_pro7_5l_slab_cpu PRIVATE Threads::Threads)

    # WAVE-144-D: Mean+k_out page-summary indexer, Joint H_q && delta_page gate, K2V2 160 B layout.
    add_executable(test_w144_d_page_summary_k2v2_cpu test_w144_d_page_summary_k2v2_cpu.cpp)
    target_include_directories(test_w144_d_page_summary_k2v2_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
    )
    target_compile_options(test_w144_d_page_summary_k2v2_cpu PRIVATE
        -O1 -g -Wall -Wextra -Werror -Wpedantic -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(test_w144_d_page_summary_k2v2_cpu PRIVATE -fsanitize=address,undefined)
    target_link_libraries(test_w144_d_page_summary_k2v2_cpu PRIVATE Threads::Threads)

    # WAVE-145-D: 2LEVEL_BOX2048+INT4_NRET3, OCuLink ZC_RING_PREEMPT 64 KiB, R4 deficit-weighted arbiter.
    add_executable(test_w145_d_pro7_preempt_box2048_r4_cpu test_w145_d_pro7_preempt_box2048_r4_cpu.cpp)
    target_include_directories(test_w145_d_pro7_preempt_box2048_r4_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
    )
    target_compile_options(test_w145_d_pro7_preempt_box2048_r4_cpu PRIVATE
        -O1 -g -Wall -Wextra -Werror -Wpedantic -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(test_w145_d_pro7_preempt_box2048_r4_cpu PRIVATE -fsanitize=address,undefined)
    target_link_libraries(test_w145_d_pro7_preempt_box2048_r4_cpu PRIVATE Threads::Threads)
endif()
