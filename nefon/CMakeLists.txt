cmake_minimum_required(VERSION 3.24)
option(MEGASLOT_USE_HIP "Build MegaSlot with AMD ROCm/HIP backend instead of CUDA" OFF)
option(NEFON_USE_HIP "Deprecated alias for MEGASLOT_USE_HIP" OFF)
option(NEFON_WMMA_BANK_COLOR
    "Enable PR #105 pinned inline-asm WMMA bank-coloring on gfx11 (measured -24.8% prefill on RX 7900 XTX)"
    OFF)
option(NEFON_ENABLE_WAVE_PRIORITY "Enable GFX11 s_setprio wave priority" OFF)
if(MEGASLOT_USE_HIP)
    set(NEFON_USE_HIP ON)
elseif(NEFON_USE_HIP)
    set(MEGASLOT_USE_HIP ON)
endif()

if(NEFON_USE_HIP)
    if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
        set(CMAKE_HIP_ARCHITECTURES "gfx1150" CACHE STRING "AMD HIP target architectures")
    endif()
    project(megaslot VERSION 0.4.28 LANGUAGES C CXX HIP)
else()
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 86)
    endif()
    project(megaslot VERSION 0.4.28 LANGUAGES C CXX CUDA)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Threads REQUIRED)
find_package(OpenMP REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(PCRE2 REQUIRED libpcre2-8)
pkg_check_modules(LIBCURL libcurl)

if(NEFON_USE_HIP)
    set(CMAKE_HIP_STANDARD 20)
    set(CMAKE_HIP_STANDARD_REQUIRED ON)
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
    find_package(hip CONFIG REQUIRED)
    find_package(hipblas CONFIG REQUIRED)

    set(NEFON_HIP_COMPAT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include/hip_compat")
    add_compile_options(
        "$<$<COMPILE_LANGUAGE:CXX>:-O3;-march=native;-Wall;-Wextra;-Wno-unused-parameter>"
        "$<$<COMPILE_LANGUAGE:HIP>:-O3;-gline-tables-only;-Wno-unused-parameter;-Wno-unused-function>"
    )
else()
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    find_package(CUDAToolkit REQUIRED)

    add_compile_options(
        "$<$<COMPILE_LANGUAGE:CXX>:-O3;-march=native;-Wall;-Wextra;-Wno-unused-parameter>"
        "$<$<COMPILE_LANGUAGE:CUDA>:-O3;-lineinfo;--expt-relaxed-constexpr;-Xcompiler=-Wall,-Wno-unused-parameter>"
    )
endif()

set(NEFON_INCLUDE_DIRS
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
    ${PCRE2_INCLUDE_DIRS}
)

set(_verify_tus
    csrc/exl3_sm86/moe_trellis_verify.cu
    csrc/exl3_sm86/moe_trellis_verify_multi.cu
    csrc/exl3_sm86/moe_trellis_verify_sk_234.cu
    csrc/exl3_sm86/moe_trellis_verify_sk_5_15_25.cu
    csrc/exl3_sm86/moe_trellis_verify_sk_6_8_35.cu
)

set(_pool_tus
    csrc/nemochonk/nemochonk_moe_pool.cu
    csrc/nemochonk/nemochonk_moe_pool_decode.cu
    csrc/nemochonk/nemochonk_moe_pool_w2_group.cu
    csrc/nemochonk/nemochonk_moe_pool_w2_group_2n.cu
    csrc/nemochonk/nemochonk_w100_b4_hybrid_moe.cu
    csrc/nemochonk/nemochonk_moe_pool_db_w1_a.cu
    csrc/nemochonk/nemochonk_moe_pool_db_w1_b.cu
    csrc/nemochonk/nemochonk_moe_pool_db_w1_c.cu
    csrc/nemochonk/nemochonk_moe_pool_db_w1_d.cu
    csrc/nemochonk/nemochonk_moe_pool_pf_w2_a.cu
    csrc/nemochonk/nemochonk_moe_pool_pf_w2_b.cu
    csrc/nemochonk/nemochonk_moe_pool_pf_w2_c.cu
    csrc/nemochonk/nemochonk_moe_pool_pf_w2_d.cu
)

set(NEFON_GPU_SOURCES
    csrc/runtime/arena_allocator.cu
    csrc/runtime/graph_any_order.cu
    csrc/runtime/host_hugepage_dma.cu
    csrc/runtime/model_weights.cu
    csrc/runtime/prefix_ring_cache.cu
    csrc/runtime/engine.cu
    csrc/runtime/qwen4_dflash2.cu
    ${_verify_tus}
    csrc/exl3_sm86/gemm_trellis_prefill.cu
    csrc/exl3_sm86/fused_hc_rmsnorm_wht128.cu
    csrc/attention/ple_engram.cu
    csrc/attention/gated_deltanet_verify.cu
    csrc/attention/qsa_paged_int8.cu
    csrc/attention/tier2_cold_kv.cu
    csrc/attention/pure_lru.cu
    csrc/photon/post_l2_chunker.cu
    csrc/spec_decode/sampler_248k.cu
    csrc/spec_decode/mtp_drafter.cu
    csrc/spec_decode/mtp_nanospec.cu
    csrc/spec_decode/dfly2_graph_runner.cu
    csrc/inkling2/inkling2_primitives.cu
    csrc/inkling2/inkling2_moe.cu
    csrc/inkling2/inkling2_exl3.cu
    csrc/inkling2/inkling2_weights.cu
    csrc/inkling2/inkling2_engine.cu
    csrc/inkling2/inkling2_dspark.cu
    csrc/inkling2/inkling2_dflash2.cu
    csrc/qwen4exp/ggml_quants.cu
    csrc/qwen4exp/qwen4exp_kernels.cu
    csrc/qwen4exp/qwen4exp_moe.cu
    csrc/qwen4exp/qwen4exp_engine.cu
    csrc/qwen4exp/qwen4exp_draft.cu
    csrc/nemochonk/nemochonk_quant.cu
    csrc/nemochonk/nemochonk_q4_trunk.cu
    csrc/nemochonk/nemochonk_kernels.cu
    csrc/nemochonk/nemochonk_decensor.cu
    csrc/nemochonk/nemochonk_runtime_lora.cu
    csrc/nemochonk/nemochonk_lora_singlepass.cu
    csrc/nemochonk/nemochonk_lora_qkv_2stage.cu
    csrc/nemochonk/nemochonk_wbalsa_kernels.cu
    csrc/nemochonk/nemochonk_page_balsa64.cu
    csrc/nemochonk/nemochonk_gdp_wy_shadow.cu
    csrc/nemochonk/nemochonk_4m_native.cu
    csrc/nemochonk/nemochonk_rqbalsa18_inplace.cu
    csrc/nemochonk/nemochonk_longctx_4m_controller.cu
    ${_pool_tus}
    csrc/nemochonk/nemochonk_engine.cu
    csrc/nemochonk/nemochonk_gdp_vgpr_fold.cu
    csrc/nemochonk/nemochonk_v4_speed_bridges.cu
    csrc/nemochonk/nemochonk_v4_leapstep.cu
    csrc/nemochonk/nemochonk_mflashkv_gpu.cu
    csrc/nemochonk/nemochonk_exemplar_draft.cu
    csrc/nemochonk/nemochonk_opticpak_runtime.cu
    csrc/nemochonk/nemochonk_opticpak_au_int8.cu
    csrc/nemochonk/nemochonk_w81_gdp_router.cu
    csrc/nemochonk/nemochonk_w100_prefill_bm32_iu8.cu
    csrc/nemochonk/nemochonk_w146_a_f1_kernels.cu
)

set(NEFON_HOST_SOURCES
    csrc/runtime/safetensors_loader.cpp
    csrc/runtime/prefix_disk_spill.cpp
    csrc/runtime/gguf_loader.cpp
    csrc/tokenizer/qwen4_tokenizer.cpp
    csrc/tokenizer/qwen4_chat_encoder.cpp
    csrc/tokenizer/tekken_tokenizer.cpp
      csrc/multimodal/video_ingest.cpp
      csrc/multimodal/vision_tower.cpp
    csrc/server/http_server.cpp
    csrc/spec_decode/constrained_grammar.cpp
    csrc/memory/lsa_memory_bank.cpp
    csrc/inkling2/inkling2_chat.cpp
    csrc/inkling2/inkling2_http_server.cpp
    csrc/qwen4exp/qwen4exp_http_server.cpp
    csrc/nemochonk/nemochonk_aql_replay.cpp
    csrc/nemochonk/nemochonk_chat.cpp
    csrc/nemochonk/nemochonk_clm_sidecar.cpp
    csrc/nemochonk/nemochonk_lora.cpp
    csrc/nemochonk/nemochonk_mxfp4_cpu.cpp
    csrc/nemochonk/nemochonk_http_server.cpp
)

set(NEFON_CORE_SOURCES ${NEFON_GPU_SOURCES} ${NEFON_HOST_SOURCES})

if(NEFON_USE_HIP)
    set_source_files_properties(${NEFON_GPU_SOURCES} PROPERTIES LANGUAGE HIP)
    # Wave-64/65: parallelize device LTO across the split pool/verify and heaviest HIP translation units.
    foreach(_nefon_heavy_tu
        ${_pool_tus}
        ${_verify_tus}
        csrc/nemochonk/nemochonk_kernels.cu
        csrc/exl3_sm86/gemm_trellis_prefill.cu
        csrc/nemochonk/nemochonk_engine.cu)
        set_property(SOURCE ${_nefon_heavy_tu} APPEND PROPERTY
            COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:HIP>:-Xoffload-linker;--lto-partitions=16>")
    endforeach()
else()
    set_source_files_properties(
        ${_verify_tus}
        PROPERTIES COMPILE_OPTIONS "--maxrregcount=128"
    )
endif()

# Audit2 A2: ship the GDP-fold kernel with VOPD dual-issue disabled and FP
# contraction off. The audited envelope (0 v_dual, 145 VGPR, 0/0 spills, 0 LDS)
# only holds with -amdgpu-enable-vopd=0; without it the shipped object emits
# 138 v_dual instructions. Genex guards the flags to HIP compilation only.
if(NEFON_USE_HIP)
    set_source_files_properties(
        csrc/nemochonk/nemochonk_gdp_vgpr_fold.cu
        csrc/nemochonk/nemochonk_prefill_sid64_sparse.cu
        csrc/nemochonk/nemochonk_prefill_box64.cu
        csrc/nemochonk/nemochonk_w125_b4_vram_box64.cu
        csrc/nemochonk/nemochonk_prefill_kv_gather.cu
        csrc/nemochonk/nemochonk_mflashkv_gpu.cu
        PROPERTIES COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:HIP>:-mllvm;-amdgpu-enable-vopd=0;-ffp-contract=off>"
    )
    set_source_files_properties(
        csrc/nemochonk/nemochonk_opticpak_runtime.cu
        csrc/nemochonk/nemochonk_opticpak_au_int8.cu
        csrc/nemochonk/nemochonk_w81_gdp_router.cu
        csrc/nemochonk/nemochonk_w100_prefill_bm32_iu8.cu
        PROPERTIES COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:HIP>:-mllvm;-amdgpu-enable-vopd=0;-ffp-contract=off>"
    )
    # Wave-81/83: keep W2 2n and EXL3 split-K/multi TUs VOPD-free (preserves --lto-partitions=16 via APPEND).
    # Keep default FP contraction enabled so hardware v_fma_f32 is emitted (removing -ffp-contract=off restores w75..w80c parity).
    foreach(_w81_novopd_tu
        csrc/nemochonk/nemochonk_rqbalsa18_inplace.cu
        csrc/nemochonk/nemochonk_v4_leapstep.cu
        csrc/nemochonk/nemochonk_moe_pool_w2_group_2n.cu
        csrc/nemochonk/nemochonk_w100_b4_hybrid_moe.cu
        csrc/exl3_sm86/moe_trellis_verify_sk_234.cu
        csrc/exl3_sm86/moe_trellis_verify_sk_5_15_25.cu
        csrc/exl3_sm86/moe_trellis_verify_sk_6_8_35.cu
        csrc/exl3_sm86/moe_trellis_verify_multi.cu)
        set_property(SOURCE ${_w81_novopd_tu} APPEND PROPERTY
            COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:HIP>:-mllvm;-amdgpu-enable-vopd=0>")
    endforeach()
    set_source_files_properties(
        csrc/nemochonk/nemochonk_v7_rdna3_kernels.cu
        csrc/nemochonk/nemochonk_gdp_wy_wmma.cu
        csrc/nemochonk/nemochonk_gdp_wy_bt32_bf16.cu
        csrc/nemochonk/nemochonk_opus_k1_moe_wmma.cu
        csrc/nemochonk/nemochonk_opus_k2_int4_scan.cu
        csrc/nemochonk/nemochonk_opus_k3_fused_norm_wht.cu
        csrc/nemochonk/nemochonk_prefill_sid64_sparse.cu
        csrc/nemochonk/nemochonk_prefill_box64.cu
        csrc/nemochonk/nemochonk_w125_b4_vram_box64.cu
        csrc/nemochonk/nemochonk_prefill_kv_gather.cu
        csrc/nemochonk/nemochonk_dfly21_drafter.cu
        csrc/nemochonk/nemochonk_lastkv_device.cu
        csrc/nemochonk/nemochonk_w146_d_kernels.cu
        csrc/nemochonk/nemochonk_w147_b_kernels.cu
        csrc/nemochonk/nemochonk_w149_a_kernels.cu
        csrc/nemochonk/nemochonk_w150_c_kernels.cu
        csrc/nemochonk/nemochonk_w151_b_kernels.cu
        PROPERTIES
            LANGUAGE HIP
    )
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
        # W12-1 / W14-1 / W14-4: Enable host-only AVX-512 + VNNI + F16C for the
        # Ryzen 9 7950X3D co-processor DSA indexer & Sparse MQA inside nemochonk_engine.cu.
        set_property(
            SOURCE csrc/nemochonk/nemochonk_engine.cu
            APPEND PROPERTY
                COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:HIP>:-Xarch_host;-mavx512f;-Xarch_host;-mavx512dq;-Xarch_host;-mavx512vl;-Xarch_host;-mavx512bw;-Xarch_host;-mavx512vnni;-Xarch_host;-mf16c>"
        )
    endif()
endif()

add_library(nefon_core STATIC ${NEFON_CORE_SOURCES})
target_compile_definitions(nefon_core PUBLIC NEFON_VERSION="${PROJECT_VERSION}")
target_compile_definitions(nefon_core PUBLIC MEGASLOT_VERSION="${PROJECT_VERSION}")
# Native-Linux pack / K: every file that includes httplib.h must see the same two values, because the linker keeps only one of the
# inline server constructors. The default listen queue holds 5 connections. When more clients connect at once, the kernel drops the
# request and the client repeats it one second later.
target_compile_definitions(nefon_core PUBLIC CPPHTTPLIB_LISTEN_BACKLOG=128 CPPHTTPLIB_TCP_NODELAY=true)
if(LIBCURL_FOUND)
    target_compile_definitions(nefon_core PUBLIC NEFON_HAS_CURL=1)
    target_include_directories(nefon_core PUBLIC ${LIBCURL_INCLUDE_DIRS})
    target_link_libraries(nefon_core PUBLIC ${LIBCURL_LIBRARIES})
endif()
if(NEFON_USE_HIP)
    target_sources(nefon_core PRIVATE
        csrc/nemochonk/nemochonk_v7_rdna3_kernels.cu
        csrc/nemochonk/nemochonk_gdp_wy_wmma.cu
        csrc/nemochonk/nemochonk_gdp_wy_bt32_bf16.cu
        csrc/nemochonk/nemochonk_opus_k1_moe_wmma.cu
        csrc/nemochonk/nemochonk_opus_k2_int4_scan.cu
        csrc/nemochonk/nemochonk_opus_k3_fused_norm_wht.cu
        csrc/nemochonk/nemochonk_prefill_sid64_sparse.cu
        csrc/nemochonk/nemochonk_prefill_box64.cu
        csrc/nemochonk/nemochonk_w125_b4_vram_box64.cu
        csrc/nemochonk/nemochonk_prefill_kv_gather.cu
        csrc/nemochonk/nemochonk_dfly21_drafter.cu
        csrc/nemochonk/nemochonk_lastkv_device.cu
        csrc/nemochonk/nemochonk_w146_d_kernels.cu
        csrc/nemochonk/nemochonk_w147_b_kernels.cu
        csrc/nemochonk/nemochonk_w149_a_kernels.cu
        csrc/nemochonk/nemochonk_w150_c_kernels.cu
        csrc/nemochonk/nemochonk_w151_b_kernels.cu)
    target_include_directories(nefon_core BEFORE PUBLIC ${NEFON_HIP_COMPAT_DIR})
    target_include_directories(nefon_core PUBLIC ${NEFON_INCLUDE_DIRS})
    target_compile_definitions(nefon_core PUBLIC
        NEFON_USE_HIP=1 __HIP_PLATFORM_AMD__=1
        NEFON_HAS_V7_RDNA3_KERNELS=1
        NEFON_HAS_GDP_WY_WMMA=1
        NEFON_HAS_OPUS_K1_K2_K3=1)
    if(CMAKE_HIP_ARCHITECTURES MATCHES "gfx12")
        target_compile_definitions(nefon_core PUBLIC NEFON_HIP_WMMA_GFX12=1)
    elseif(CMAKE_HIP_ARCHITECTURES MATCHES "gfx11")
        target_compile_definitions(nefon_core PUBLIC NEFON_HIP_WMMA_GFX11=1)
    endif()
    # W53A: PR #105 pins v_wmma operands to fixed register windows via inline asm
    # (acc v[0:63], A v[66:81], B v[83:98]). On RX 7900 XTX / ROCm 10.3 that measured
    # -24.8% prefill throughput (4,321.5 -> 3,250.1 tok/s) at IDENTICAL occupancy
    # (2 CTAs/WGP), identical LDS and 0 VGPR spills, because asm("v[...]") operand
    # pinning stops LLVM's machine scheduler from interleaving v_wmma with
    # ds_load_b128 / trellis-unpack ALU and forces redundant v_mov staging copies.
    # Default OFF => compiler-allocated WMMA everywhere (dense IU8 + FP16 prefill,
    # GDP-WY C16 mixer, routed-MoE pool). Re-pin with -DNEFON_WMMA_BANK_COLOR=ON.
    if(NOT NEFON_WMMA_BANK_COLOR)
        target_compile_definitions(nefon_core PUBLIC NEFON_DISABLE_WMMA_BANK_COLOR=1)
    endif()
    if(NEFON_ENABLE_WAVE_PRIORITY AND CMAKE_HIP_ARCHITECTURES MATCHES "gfx11")
        target_compile_options(nefon_core PRIVATE
            "$<$<COMPILE_LANGUAGE:HIP>:-mllvm;-amdgpu-set-wave-priority=1>")
    endif()
    if(UNIX AND NOT APPLE)
        find_library(NEFON_HSA_RUNTIME_LIB hsa-runtime64
            HINTS "${ROCM_PATH}/lib" "$ENV{ROCM_PATH}/lib" "/opt/rocm/lib")
        find_path(NEFON_HSA_INCLUDE_DIR hsa/hsa.h
            HINTS "${ROCM_PATH}/include" "$ENV{ROCM_PATH}/include" "/opt/rocm/include")
        if(NEFON_HSA_RUNTIME_LIB AND NEFON_HSA_INCLUDE_DIR)
            target_include_directories(nefon_core PUBLIC "${NEFON_HSA_INCLUDE_DIR}")
            target_compile_definitions(nefon_core PUBLIC NEFON_HAS_HSA_RUNTIME=1)
            target_link_libraries(nefon_core PUBLIC "${NEFON_HSA_RUNTIME_LIB}")
        endif()
    endif()
    target_compile_options(nefon_core PUBLIC
        "$<$<COMPILE_LANGUAGE:CXX>:-include;${NEFON_HIP_COMPAT_DIR}/cuda_runtime.h>"
        "$<$<COMPILE_LANGUAGE:HIP>:-include;${NEFON_HIP_COMPAT_DIR}/cuda_runtime.h>"
    )
    # Native-Linux pack / A: NEFON_GRAPH_ANY_ORDER. The wrappers live in csrc/runtime/graph_any_order.cu.
    foreach(_ao_fn hipLaunchKernel hipMemcpyAsync hipMemsetAsync hipEventRecord hipStreamWaitEvent
            hipLaunchHostFunc hipStreamEndCapture)
        target_link_options(nefon_core INTERFACE "LINKER:--wrap=${_ao_fn}")
    endforeach()
    target_link_libraries(nefon_core PUBLIC
        hip::host
        roc::hipblas
        ${PCRE2_LIBRARIES}
        Threads::Threads
        ${CMAKE_DL_LIBS}
      OpenMP::OpenMP_CXX
    )
else()
    target_include_directories(nefon_core PUBLIC ${NEFON_INCLUDE_DIRS})
    target_link_libraries(nefon_core PUBLIC
        CUDA::cudart
        CUDA::cuda_driver
        CUDA::cublas
        ${PCRE2_LIBRARIES}
        Threads::Threads
        ${CMAKE_DL_LIBS}
      OpenMP::OpenMP_CXX
    )
endif()

add_executable(megaslot-serve csrc/server/main_serve.cpp)
target_link_libraries(megaslot-serve PRIVATE nefon_core)
add_custom_command(TARGET megaslot-serve POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "$<TARGET_FILE:megaslot-serve>"
            "$<TARGET_FILE_DIR:megaslot-serve>/nefon-serve${CMAKE_EXECUTABLE_SUFFIX}"
    COMMENT "Installing backward-compatible nefon-serve launcher copy")

add_executable(megaslot-lsa-dump csrc/tools/lsa_dump.cpp)
target_link_libraries(megaslot-lsa-dump PRIVATE nefon_core)
add_custom_command(TARGET megaslot-lsa-dump POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "$<TARGET_FILE:megaslot-lsa-dump>"
            "$<TARGET_FILE_DIR:megaslot-lsa-dump>/nefon-lsa-dump${CMAKE_EXECUTABLE_SUFFIX}"
    COMMENT "Installing backward-compatible nefon-lsa-dump launcher copy")

# Standalone CPU Tier-2 --clm-cold offline packer (header-only, no nefon_core).
add_executable(megaslot-clm-pack tools/megaslot_clm_pack.cpp)
target_include_directories(megaslot-clm-pack PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include)

if(NEFON_USE_HIP AND UNIX AND NOT APPLE AND NEFON_HSA_RUNTIME_LIB AND NEFON_HSA_INCLUDE_DIR)
    add_executable(pm4_aql_replay_bench tools/pm4_aql_replay_bench.cpp)
    set_source_files_properties(tools/pm4_aql_replay_bench.cpp PROPERTIES LANGUAGE HIP)
    target_include_directories(pm4_aql_replay_bench PRIVATE "${NEFON_HSA_INCLUDE_DIR}")
    target_link_libraries(pm4_aql_replay_bench PRIVATE hip::host "${NEFON_HSA_RUNTIME_LIB}" ${CMAKE_DL_LIBS})
endif()

# ---------------------------------------------------------------------------
# Tests. `ctest` in the build dir runs every test that needs no model weights.
#   NEFON_TEST_MODEL_DIR / MEGASLOT_TEST_MODEL_DIR: when set, model-backed tests are registered
#   (they also need the PHOTON / DFly2 adapters, see the test file headers).
#   tests/test_photon_prefix_e2e.py is a client for a running megaslot-serve (or the
#   backward-compatible nefon-serve copy) and is run
#   by hand: python3 tests/test_photon_prefix_e2e.py --url http://127.0.0.1:8902
# ---------------------------------------------------------------------------
include(CTest)
set(NEFON_TEST_MODEL_DIR "" CACHE PATH
    "Qwen4-35B-A3B EXL3 model directory; when set, model-backed tests are registered in ctest")
set(MEGASLOT_TEST_MODEL_DIR "" CACHE PATH
    "MegaSlot alias for NEFON_TEST_MODEL_DIR; when set, model-backed tests are registered in ctest")
if(MEGASLOT_TEST_MODEL_DIR AND NOT NEFON_TEST_MODEL_DIR)
    set(NEFON_TEST_MODEL_DIR "${MEGASLOT_TEST_MODEL_DIR}")
endif()
if(BUILD_TESTING)
    if(NEFON_USE_HIP)
        set_source_files_properties(
            tests/test_prefix_ring_cache.cu tests/test_photon_prefix_capture.cu
            tests/test_tier2_hot_tier.cu tests/test_hip_fused_parity.cu tests/test_qsa_lora.cu
            tests/test_ple_decode_parity.cu tests/test_coprune_verify.cu tests/test_df2_fused_kv.cu tests/test_pure_lru.cu tests/test_hip_nt_parity.cu tests/test_mtp_window_ring.cu tests/test_mtp_fast_draft.cu tests/test_ple_int8_parity.cu tests/test_hip_splitk_fusion.cu tests/test_s2_moe_redirect.cu tests/test_think_gdn_decay.cu tests/test_statetier_imprint.cu
            tests/test_kvarn_pp_scale.cu tests/test_shared_expert_lora.cu tests/test_mtp_nanospec.cu tests/test_gdn_conv_sweep_fuse.cu tests/test_hc_int4_parity.cu tests/test_exl3_multi_bpw.cu tests/test_exl3_half_bit_parity.cu
            PROPERTIES LANGUAGE HIP)
    endif()
    # Streaming UTF-8 decoder (CPU).
    add_executable(test_utf8_stream tests/test_utf8_stream.cpp)
    target_link_libraries(test_utf8_stream PRIVATE nefon_core)
    add_test(NAME utf8_stream COMMAND test_utf8_stream)

    add_executable(test_prefix_hash_chain tests/test_prefix_hash_chain.cpp)
    target_link_libraries(test_prefix_hash_chain PRIVATE nefon_core)
    add_test(NAME prefix_hash_chain COMMAND test_prefix_hash_chain)

    # Tool-call parameter decoding (CPU).
    add_executable(test_tool_call_params tests/test_tool_call_params.cpp)
    target_link_libraries(test_tool_call_params PRIVATE nefon_core)
    add_test(NAME tool_call_params COMMAND test_tool_call_params)
    # GaaD-lite XML <tool_call> jump-forward drafter (CPU).
    add_executable(test_gaad_lite tests/test_gaad_lite.cpp)
    target_link_libraries(test_gaad_lite PRIVATE nefon_core)
    add_test(NAME gaad_lite COMMAND test_gaad_lite)

    add_executable(test_prefix_disk_spill tests/test_prefix_disk_spill.cpp)
    target_link_libraries(test_prefix_disk_spill PRIVATE nefon_core)
    add_test(NAME prefix_disk_spill COMMAND test_prefix_disk_spill)

    # Video/image ingestion: source policy, sniffing, base64, token planning, placeholders (CPU).
    add_executable(test_video_ingest tests/test_video_ingest.cpp)
    target_link_libraries(test_video_ingest PRIVATE nefon_core)
    add_test(NAME video_ingest COMMAND test_video_ingest)

    # Vision tower: real weights, embed shape + finiteness (CPU ViT; needs a CUDA
    # context for the safetensors pinned staging buffer). Skips without a model.
    add_executable(test_vision_tower_weights tests/test_vision_tower_weights.cpp)
    target_link_libraries(test_vision_tower_weights PRIVATE nefon_core)
    add_test(NAME vision_tower_weights COMMAND test_vision_tower_weights)

    # Chat encoder: text-only parity + multimodal placeholder / injection contracts (CPU).
    add_executable(test_multimodal_encoder tests/test_multimodal_encoder.cpp)
    target_link_libraries(test_multimodal_encoder PRIVATE nefon_core)
    add_test(NAME multimodal_encoder COMMAND test_multimodal_encoder)

    # HTTP server helper contracts (CPU).
    add_executable(test_server_helpers tests/test_server_helpers.cpp)
    target_link_libraries(test_server_helpers PRIVATE nefon_core)
    add_test(NAME server_helpers COMMAND test_server_helpers)

    # Wave-47 atomic <tools> schema extraction, BM25+MMR selection, and pin sampling (CPU).
    add_executable(test_tool_schema_index_cpu tests/test_tool_schema_index_cpu.cpp)
    target_include_directories(test_tool_schema_index_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME tool_schema_index_cpu COMMAND test_tool_schema_index_cpu)

    # Packet #18 (7A): Exemplar Draft Memory bookkeeping and kernel reference (CPU).
    add_executable(test_exemplar_draft_cpu tests/test_exemplar_draft_cpu.cpp)
    target_include_directories(test_exemplar_draft_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME exemplar_draft_cpu COMMAND test_exemplar_draft_cpu)

    # Wave-47A V4-Nested-Exact 2x1 adapter loader & PyTorch-vs-C++ parity (CPU).
    add_executable(test_v4_nested_adapter_cpu tests/test_v4_nested_adapter_cpu.cpp)
    target_include_directories(test_v4_nested_adapter_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME v4_nested_adapter_cpu COMMAND test_v4_nested_adapter_cpu)

    # Wave-56 V4-Full-Speed plan/prefix-cache CPU plans (header-only, HIP-free).
    add_executable(test_v4_prefix_cache_cpu tests/test_v4_prefix_cache_cpu.cpp)
    target_include_directories(test_v4_prefix_cache_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME v4_prefix_cache_cpu COMMAND test_v4_prefix_cache_cpu)

    add_executable(test_v4_seg8m_sb_plan_cpu tests/test_v4_seg8m_sb_plan_cpu.cpp)
    target_include_directories(test_v4_seg8m_sb_plan_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME v4_seg8m_sb_plan_cpu COMMAND test_v4_seg8m_sb_plan_cpu)

    add_executable(test_w110b_v4_seg_graphs_and_pipeline_cpu tests/test_w110b_v4_seg_graphs_and_pipeline_cpu.cpp)
    target_include_directories(test_w110b_v4_seg_graphs_and_pipeline_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/pro7_sidecar)
    if(UNIX AND NOT APPLE)
        target_link_libraries(test_w110b_v4_seg_graphs_and_pipeline_cpu PRIVATE pthread)
    endif()
    add_test(NAME w110b_v4_seg_graphs_and_pipeline_cpu COMMAND test_w110b_v4_seg_graphs_and_pipeline_cpu)

    add_executable(test_v4_batch_gdp_plan_cpu tests/test_v4_batch_gdp_plan_cpu.cpp)
    target_include_directories(test_v4_batch_gdp_plan_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME v4_batch_gdp_plan_cpu COMMAND test_v4_batch_gdp_plan_cpu)

    # Wave-56 Phase-A Omni inputs_embeds Stage-1 CPU contract (SHM wire, validation, Hash128 identity, JSON walkers).
    # Needs third_party for nlohmann json.hpp (nemochonk_omni_shm.hpp reuses the host SHA-256 in nemochonk_memory_algebra_100m.hpp).
    add_executable(test_omni_inputs_embeds_cpu tests/test_omni_inputs_embeds_cpu.cpp)
    target_include_directories(test_omni_inputs_embeds_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME omni_inputs_embeds_cpu COMMAND test_omni_inputs_embeds_cpu)

    # Wave-56 MQA hot/cold flash sparse blueprint CPU checks (header-only, HIP-free).
    add_executable(test_mqa_hot_cold_cpu tests/test_mqa_hot_cold_cpu.cpp)
    target_include_directories(test_mqa_hot_cold_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME mqa_hot_cold_cpu COMMAND test_mqa_hot_cold_cpu)

    # Wave-91 Track 3 (W91-P1): Routed-MoE W2 IU8 + Zero-Copy A[3]/B[2][4] ring CPU checks.
    add_executable(test_w91_prefill_w2_iu8_cpu tests/test_w91_prefill_w2_iu8_cpu.cpp)
    target_include_directories(test_w91_prefill_w2_iu8_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_definitions(test_w91_prefill_w2_iu8_cpu PRIVATE
        SETTINGS_REGISTRY_PATH="${CMAKE_CURRENT_SOURCE_DIR}/include/settings_registry.hpp")
    add_test(NAME w91_prefill_w2_iu8_cpu COMMAND test_w91_prefill_w2_iu8_cpu)

    # Wave-92 Track 5 (W92-P2): OpusK2 V2_INLINE Q8R upper-bound screen + lazy 0-ULP Q12 rescore CPU checks.
    add_executable(test_w92_prefill_dsa_inline_q8r_cpu tests/test_w92_prefill_dsa_inline_q8r_cpu.cpp)
    target_include_directories(test_w92_prefill_dsa_inline_q8r_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_definitions(test_w92_prefill_dsa_inline_q8r_cpu PRIVATE
        SETTINGS_REGISTRY_PATH="${CMAKE_CURRENT_SOURCE_DIR}/include/settings_registry.hpp")
    add_test(NAME w92_prefill_dsa_inline_q8r_cpu COMMAND test_w92_prefill_dsa_inline_q8r_cpu)

    # Strata/PolyStrata agent serving: exact-prefix reasoning restoration, message-boundary
    # checkpoints, Anthropic cache_control breakpoints, non-evicting warm-up guard (CPU).
    add_executable(test_poly_serving_prefix tests/test_poly_serving_prefix.cpp)
    target_link_libraries(test_poly_serving_prefix PRIVATE nefon_core)
    add_test(NAME poly_serving_prefix COMMAND test_poly_serving_prefix)

    # Native C++20 constrained decoding: JSON object / JSON Schema / Qwen4 XML
    # tool-call grammar, token bitmask cache, forced-token fast path (CPU).
    add_executable(test_poly_constrained_grammar tests/test_poly_constrained_grammar.cpp)
    target_link_libraries(test_poly_constrained_grammar PRIVATE nefon_core)
    add_test(NAME poly_constrained_grammar COMMAND test_poly_constrained_grammar)

    # Packet #18 (3D): speculation inside grammar-constrained output (CPU).
    add_executable(test_spec_grammar_cpu tests/test_spec_grammar_cpu.cpp)
    target_link_libraries(test_spec_grammar_cpu PRIVATE nefon_core)
    add_test(NAME spec_grammar_cpu COMMAND test_spec_grammar_cpu)

    # Wave-95 (Invention AD): Grammar-Forced Zero-Verify Speculative Packing (CPU).
    add_executable(test_w95_grammar_spec_pack_cpu tests/test_w95_grammar_spec_pack_cpu.cpp)
    target_link_libraries(test_w95_grammar_spec_pack_cpu PRIVATE nefon_core)
    target_compile_definitions(test_w95_grammar_spec_pack_cpu PRIVATE
        SETTINGS_REGISTRY_PATH="${CMAKE_CURRENT_SOURCE_DIR}/include/settings_registry.hpp"
        HTTP_SERVER_CPP_PATH="${CMAKE_CURRENT_SOURCE_DIR}/csrc/nemochonk/nemochonk_http_server.cpp")
    add_test(NAME w95_grammar_spec_pack_cpu COMMAND test_w95_grammar_spec_pack_cpu)

    # Source guard: no popen()/system()/fork() in server code (shell injection /
    # fork() -> ENOMEM after cudaHostRegister of hugepage arenas).
    find_package(Python3 COMPONENTS Interpreter)
    if(Python3_FOUND)
        add_test(NAME no_fork_or_shell
                 COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_no_fork_or_shell.py
                         ${CMAKE_CURRENT_SOURCE_DIR}/csrc ${CMAKE_CURRENT_SOURCE_DIR}/include)
    endif()

    # CPU-only: MegaSlot SNES Studio Console v4 UI + LiveSessionMonitor + LivingCoreApi.
    add_executable(test_megaslot_ui_api tests/test_megaslot_ui_api.cpp)
    target_include_directories(test_megaslot_ui_api PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME megaslot_ui_api COMMAND test_megaslot_ui_api)

    # CPU-only: Wave-104 Track F multi-batch B=4 + queue LiveSessionMonitor telemetry suite.
    add_executable(test_w104_multibatch_live_monitor_cpu tests/test_w104_multibatch_live_monitor_cpu.cpp)
    target_include_directories(test_w104_multibatch_live_monitor_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w104_multibatch_live_monitor_cpu COMMAND test_w104_multibatch_live_monitor_cpu)

    # CPU-only: PolyStrata curated draft vocabulary (loader/remap), the Q4_0 block-32
    # planar draft-head math the GEMV kernels call, and the NEFON_* settings registry.
    # Header-only on purpose: no GPU, no nefon_core, runs in seconds.
    add_executable(test_poly_draft_vocab_registry tests/test_poly_draft_vocab_registry.cpp)
    target_include_directories(test_poly_draft_vocab_registry PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME poly_draft_vocab_registry COMMAND test_poly_draft_vocab_registry)

    # CPU-only: the offline draft-vocabulary generator on a synthetic tokenizer.json.
    if(Python3_FOUND)
        add_test(NAME poly_draft_vocab_generator
                 COMMAND ${Python3_EXECUTABLE}
                         ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_build_draft_vocab.py)
    endif()

    add_executable(test_prefix_ring_cache tests/test_prefix_ring_cache.cu)
    target_link_libraries(test_prefix_ring_cache PRIVATE nefon_core)
    add_test(NAME prefix_ring_cache COMMAND test_prefix_ring_cache)
    set_tests_properties(prefix_ring_cache PROPERTIES LABELS "gpu")

    add_executable(test_statetier_imprint tests/test_statetier_imprint.cu)
    target_link_libraries(test_statetier_imprint PRIVATE nefon_core)
    add_test(NAME statetier_imprint COMMAND test_statetier_imprint)
    set_tests_properties(statetier_imprint PROPERTIES LABELS "gpu")

    add_executable(test_tier2_hot_tier tests/test_tier2_hot_tier.cu)
    target_link_libraries(test_tier2_hot_tier PRIVATE nefon_core)
    add_test(NAME tier2_hot_tier COMMAND test_tier2_hot_tier)
    set_tests_properties(tier2_hot_tier PROPERTIES LABELS "gpu")

    # Fused-path parity for PR #20 (HC single-pass, multi-WHT, GDN prefill, MTP norm+WHT).
    add_executable(test_hip_fused_parity tests/test_hip_fused_parity.cu)
    target_link_libraries(test_hip_fused_parity PRIVATE nefon_core)
    add_test(NAME hip_fused_parity COMMAND test_hip_fused_parity)
    set_tests_properties(hip_fused_parity PROPERTIES LABELS "gpu")

    # Think-scoped GDN log-decay control (nullptr/0 bit-exact, CPU FP32 reference, prefill ignore).
    add_executable(test_think_gdn_decay tests/test_think_gdn_decay.cu)
    target_link_libraries(test_think_gdn_decay PRIVATE nefon_core)
    add_test(NAME think_gdn_decay COMMAND test_think_gdn_decay)
    set_tests_properties(think_gdn_decay PROPERTIES LABELS "gpu")

    # Windowed-MTP sliding sink+ring parity / wrap / rollback (synthetic weights, GPU).
    add_executable(test_mtp_window_ring tests/test_mtp_window_ring.cu)
    target_link_libraries(test_mtp_window_ring PRIVATE nefon_core)
    add_test(NAME mtp_window_ring COMMAND test_mtp_window_ring)
    set_tests_properties(mtp_window_ring PROPERTIES LABELS "gpu")

    # NanoSpec sub-vocab INT8 MTP LM-head parity / dedup / FIFO / disabled-noop (GPU).
    add_executable(test_mtp_nanospec tests/test_mtp_nanospec.cu)
    target_link_libraries(test_mtp_nanospec PRIVATE nefon_core)
    add_test(NAME mtp_nanospec COMMAND test_mtp_nanospec)
    set_tests_properties(mtp_nanospec PROPERTIES LABELS "gpu")

    # HIP M=1 Split-K / MoE router epilogue fusion parity (fuse=0 vs fuse=1).
    add_executable(test_hip_splitk_fusion tests/test_hip_splitk_fusion.cu)
    target_link_libraries(test_hip_splitk_fusion PRIVATE nefon_core)
    add_test(NAME hip_splitk_fusion COMMAND test_hip_splitk_fusion)
    set_tests_properties(hip_splitk_fusion PROPERTIES LABELS "gpu")

    # MTP Step-0 QSA indexer reuse parity (synthetic weights, GPU).
    add_executable(test_mtp_idx_reuse tests/test_mtp_idx_reuse.cu)
    target_link_libraries(test_mtp_idx_reuse PRIVATE nefon_core)
    add_test(NAME mtp_idx_reuse COMMAND test_mtp_idx_reuse)
    set_tests_properties(mtp_idx_reuse PROPERTIES LABELS "gpu")

    # GDN M=1 Conv1d+Sweep fusion parity (fuse=0 vs fuse=1, linear + speculative_verify).
    add_executable(test_gdn_conv_sweep_fuse tests/test_gdn_conv_sweep_fuse.cu)
    target_link_libraries(test_gdn_conv_sweep_fuse PRIVATE nefon_core)
    add_test(NAME gdn_conv_sweep_fuse COMMAND test_gdn_conv_sweep_fuse)
    set_tests_properties(gdn_conv_sweep_fuse PROPERTIES LABELS "gpu")

    # HC-Mixer WHT-128 rotated INT4-g32 parity & quantizer edge cases (GPU).
    add_executable(test_hc_int4_parity tests/test_hc_int4_parity.cu)
    target_link_libraries(test_hc_int4_parity PRIVATE nefon_core)
    add_test(NAME hc_int4_parity COMMAND test_hc_int4_parity)
    set_tests_properties(hc_int4_parity PROPERTIES LABELS "gpu")

    # PLE fused key/value projection decode parity for M = 1, 2, 4, 6, 7, 8 (CPU FP32 reference).
    add_executable(test_ple_decode_parity tests/test_ple_decode_parity.cu)
    target_link_libraries(test_ple_decode_parity PRIVATE nefon_core)
    add_test(NAME ple_decode_parity COMMAND test_ple_decode_parity)
    set_tests_properties(ple_decode_parity PROPERTIES LABELS "gpu")

    # DFlash2 fused Q8 K/V projection decode parity for M = 1..8 against baseline.
    add_executable(test_df2_fused_kv tests/test_df2_fused_kv.cu)
    target_link_libraries(test_df2_fused_kv PRIVATE nefon_core)
    add_test(NAME df2_fused_kv COMMAND test_df2_fused_kv)
    set_tests_properties(df2_fused_kv PROPERTIES LABELS "gpu")

    # PureLRU GPU cache manager (HIP Wave32 / CUDA Warp32): seeding, LRU order, capacity.
    add_executable(test_pure_lru tests/test_pure_lru.cu)
    target_link_libraries(test_pure_lru PRIVATE nefon_core)
    add_test(NAME pure_lru COMMAND test_pure_lru)
    set_tests_properties(pure_lru PROPERTIES LABELS "gpu")

    # EXL3 multi-BPW dequant + linear parity (K = 1,2,3,4,5,6,8).
    add_executable(test_exl3_multi_bpw tests/test_exl3_multi_bpw.cu)
    target_link_libraries(test_exl3_multi_bpw PRIVATE nefon_core)
    add_test(NAME exl3_multi_bpw COMMAND test_exl3_multi_bpw)
    set_tests_properties(exl3_multi_bpw PROPERTIES LABELS "gpu")

    # EXL3 half-bit (1.5 / 2.5 / 3.5 bpw, K=15/25/35, mul1) bit-exact + MoE parity.
    add_executable(test_exl3_half_bit_parity tests/test_exl3_half_bit_parity.cu)
    target_link_libraries(test_exl3_half_bit_parity PRIVATE nefon_core)
    add_test(NAME exl3_half_bit_parity COMMAND test_exl3_half_bit_parity)
    set_tests_properties(exl3_half_bit_parity PROPERTIES LABELS "gpu")
    add_test(NAME exl3_half_bit_cpu COMMAND test_exl3_half_bit_parity --cpu-only)

    # Non-temporal weight load parity (NT=false vs NT=true) for EXL3 dense/MoE + INT8 HC mixer.
    add_executable(test_hip_nt_parity tests/test_hip_nt_parity.cu)
    target_link_libraries(test_hip_nt_parity PRIVATE nefon_core)
    add_test(NAME hip_nt_parity COMMAND test_hip_nt_parity)
    set_tests_properties(hip_nt_parity PROPERTIES LABELS "gpu")

    # Fast MTP draft: zero-sync GPU token chain and BF16 embed gather.
    add_executable(test_mtp_fast_draft tests/test_mtp_fast_draft.cu)
    target_link_libraries(test_mtp_fast_draft PRIVATE nefon_core)
    add_test(NAME mtp_fast_draft COMMAND test_mtp_fast_draft)
    set_tests_properties(mtp_fast_draft PROPERTIES LABELS "gpu")

    # PLE per-row symmetric INT8 projection parity (quantizer + full M=1/4/32 forward + FP16 fallback).
    add_executable(test_ple_int8_parity tests/test_ple_int8_parity.cu)
    target_link_libraries(test_ple_int8_parity PRIVATE nefon_core)
    add_test(NAME ple_int8_parity COMMAND test_ple_int8_parity)
    set_tests_properties(ple_int8_parity PROPERTIES LABELS "gpu")

    # CPU-only sweep over the PHOTON prefix layout guards (front anchor, split, leaf).
    add_executable(test_photon_prefix_layout tests/test_photon_prefix_layout.cpp)
    target_include_directories(test_photon_prefix_layout PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME photon_prefix_layout COMMAND test_photon_prefix_layout)

    # CPU-only: how a client's thinking budget combines with the server default.
    add_executable(test_think_budget tests/test_think_budget.cpp)
    target_include_directories(test_think_budget PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME think_budget COMMAND test_think_budget)

    # CPU-only: EVICT-lite MTP cost-utility planner (header-only, no GPU needed).
    add_executable(test_evict_mtp tests/test_evict_mtp.cpp)
    target_include_directories(test_evict_mtp PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME evict_mtp COMMAND test_evict_mtp)

    # CPU-only: exact overthinking-marker matching + think-scoped verify row masks.
    add_executable(test_overthink_penalty tests/test_overthink_penalty.cpp)
    target_include_directories(test_overthink_penalty PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME overthink_penalty COMMAND test_overthink_penalty)

    # Prefix-hit telemetry classifier + CacheScout async prefetch worker (CPU).
    add_executable(test_prefix_scout tests/test_prefix_scout.cpp)
    target_include_directories(test_prefix_scout PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(test_prefix_scout PRIVATE Threads::Threads)
    add_test(NAME prefix_scout COMMAND test_prefix_scout)

    # CPU-only: LSA pre-RoPE NEOX inverse rotation roundtrip.
    add_executable(test_lsa_rope_utils tests/test_lsa_rope_utils.cpp)
    target_include_directories(test_lsa_rope_utils PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME lsa_rope_utils COMMAND test_lsa_rope_utils)

    # CPU-only: PolyStrata batch-speculation lane (ladder / fixed buckets /
    # per-slot isolation), MADV_NOHUGEPAGE host-pool guard, Warm-Pin mirror
    # accounting, EXPDEC LDS staging parity, PLE-AHEAD lookaside.
    add_executable(test_poly_batch_spec_moe tests/test_poly_batch_spec_moe.cpp)
    target_include_directories(test_poly_batch_spec_moe PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(test_poly_batch_spec_moe PRIVATE Threads::Threads)
    add_test(NAME poly_batch_spec_moe COMMAND test_poly_batch_spec_moe)

    # CPU-only: Phase-1 Multi-Tenant PHOTON-LSA Memory Bank + KVGov Boundary Salting + Auth/ACL.
    add_executable(test_lsa_memory_bank tests/test_lsa_memory_bank.cpp)
    target_link_libraries(test_lsa_memory_bank PRIVATE nefon_core)
    add_test(NAME lsa_memory_bank COMMAND test_lsa_memory_bank)

    # Inkling-2 config schedule + NVFP4 / MXFP8 dequant primitives (GPU).
    if(NEFON_USE_HIP)
        set_source_files_properties(tests/test_nvfp4_mxfp8.cu PROPERTIES LANGUAGE HIP)
        set_source_files_properties(tests/test_inkling2_primitives.cu PROPERTIES LANGUAGE HIP)
        set_source_files_properties(tests/test_inkling2_moe.cu PROPERTIES LANGUAGE HIP)
        set_source_files_properties(tests/test_inkling2_engine.cu PROPERTIES LANGUAGE HIP)
        set_source_files_properties(tests/test_kvarn_kv.cu PROPERTIES LANGUAGE HIP)
        set_source_files_properties(tests/test_ggml_quants.cu PROPERTIES LANGUAGE HIP)
        set_source_files_properties(tests/test_qwen4exp_draft.cu PROPERTIES LANGUAGE HIP)
        set_source_files_properties(tests/test_hip_qsa_parity.cu PROPERTIES LANGUAGE HIP)
        set_source_files_properties(tests/test_qsa_int8_indexer.cu PROPERTIES LANGUAGE HIP)
        set_source_files_properties(tests/test_mtp_idx_reuse.cu PROPERTIES LANGUAGE HIP)
        set_source_files_properties(tests/test_shared_expert_lora.cu PROPERTIES LANGUAGE HIP)
        set_source_files_properties(tests/test_mtp_nanospec.cu PROPERTIES LANGUAGE HIP)
        set_source_files_properties(tests/test_gdn_conv_sweep_fuse.cu PROPERTIES LANGUAGE HIP)
        set_source_files_properties(tests/test_hc_int4_parity.cu PROPERTIES LANGUAGE HIP)
        set_source_files_properties(tests/test_nemochonk_gpu_parity.cu PROPERTIES LANGUAGE HIP)
        set_source_files_properties(tests/test_nemochonk_gpu_bench.cu PROPERTIES LANGUAGE HIP)
    endif()
    add_executable(test_ggml_quants tests/test_ggml_quants.cu)
    target_link_libraries(test_ggml_quants PRIVATE nefon_core)
    add_test(NAME ggml_quants COMMAND test_ggml_quants)
    set_tests_properties(ggml_quants PROPERTIES LABELS "gpu")
    add_executable(test_qwen4exp_draft tests/test_qwen4exp_draft.cu)
    target_link_libraries(test_qwen4exp_draft PRIVATE nefon_core)
    add_test(NAME qwen4exp_draft COMMAND test_qwen4exp_draft)
    set_tests_properties(qwen4exp_draft PROPERTIES LABELS "gpu")
    add_executable(test_kvarn_kv tests/test_kvarn_kv.cu)
    target_link_libraries(test_kvarn_kv PRIVATE nefon_core)
    add_test(NAME kvarn_kv COMMAND test_kvarn_kv)
    set_tests_properties(kvarn_kv PROPERTIES LABELS "gpu")
    add_executable(test_kvarn_pp_scale tests/test_kvarn_pp_scale.cu)
    target_link_libraries(test_kvarn_pp_scale PRIVATE nefon_core)
    add_test(NAME kvarn_pp_scale COMMAND test_kvarn_pp_scale)
    set_tests_properties(kvarn_pp_scale PROPERTIES LABELS "gpu")
    add_executable(test_hip_qsa_parity tests/test_hip_qsa_parity.cu)
    target_link_libraries(test_hip_qsa_parity PRIVATE nefon_core)
    add_test(NAME hip_qsa_parity COMMAND test_hip_qsa_parity)
    set_tests_properties(hip_qsa_parity PROPERTIES LABELS "gpu")
    add_executable(test_qsa_int8_indexer tests/test_qsa_int8_indexer.cu)
    target_link_libraries(test_qsa_int8_indexer PRIVATE nefon_core)
    add_test(NAME qsa_int8_indexer COMMAND test_qsa_int8_indexer)
    set_tests_properties(qsa_int8_indexer PROPERTIES LABELS "gpu")
    add_executable(test_nvfp4_mxfp8 tests/test_nvfp4_mxfp8.cu)
    target_link_libraries(test_nvfp4_mxfp8 PRIVATE nefon_core)
    add_test(NAME nvfp4_mxfp8 COMMAND test_nvfp4_mxfp8)
    set_tests_properties(nvfp4_mxfp8 PROPERTIES LABELS "gpu")

    add_executable(test_qsa_lora tests/test_qsa_lora.cu)
    target_link_libraries(test_qsa_lora PRIVATE nefon_core)
    add_test(NAME qsa_lora COMMAND test_qsa_lora)
    set_tests_properties(qsa_lora PROPERTIES LABELS "gpu")

    # LuckySpec Module A (CoPrune+ Safe): verify worklist pruning vs CPU reference.
    add_executable(test_coprune_verify tests/test_coprune_verify.cu)
    target_link_libraries(test_coprune_verify PRIVATE nefon_core)
    add_test(NAME coprune_verify COMMAND test_coprune_verify)
    set_tests_properties(coprune_verify PROPERTIES LABELS "gpu")

    # S2-MoE Safe Verify Expert Redirect: weak singleton tail redirect vs baseline.
    add_executable(test_s2_moe_redirect tests/test_s2_moe_redirect.cu)
    target_link_libraries(test_s2_moe_redirect PRIVATE nefon_core)
    add_test(NAME s2_moe_redirect COMMAND test_s2_moe_redirect)
    set_tests_properties(s2_moe_redirect PROPERTIES LABELS "gpu")

    # PEFT Shared-Expert LoRA loader + GPU parity across M=1, 4, 32 (rank=0, 32, 64).
    add_executable(test_shared_expert_lora tests/test_shared_expert_lora.cu)
    target_link_libraries(test_shared_expert_lora PRIVATE nefon_core)
    add_test(NAME shared_expert_lora COMMAND test_shared_expert_lora)
    set_tests_properties(shared_expert_lora PROPERTIES LABELS "gpu")

    add_executable(test_inkling2_primitives tests/test_inkling2_primitives.cu)
    target_link_libraries(test_inkling2_primitives PRIVATE nefon_core)
    add_test(NAME inkling2_primitives COMMAND test_inkling2_primitives)
    set_tests_properties(inkling2_primitives PROPERTIES LABELS "gpu")

    add_executable(test_inkling2_moe tests/test_inkling2_moe.cu)
    target_link_libraries(test_inkling2_moe PRIVATE nefon_core)
    add_test(NAME inkling2_moe COMMAND test_inkling2_moe)
    set_tests_properties(inkling2_moe PROPERTIES LABELS "gpu")

    add_executable(test_inkling2_engine tests/test_inkling2_engine.cu)
    target_link_libraries(test_inkling2_engine PRIVATE nefon_core)
    add_test(NAME inkling2_engine COMMAND test_inkling2_engine)
    set_tests_properties(inkling2_engine PROPERTIES LABELS "gpu")

    add_executable(test_inkling2_chat tests/test_inkling2_chat.cpp)
    target_link_libraries(test_inkling2_chat PRIVATE nefon_core)
    add_test(NAME inkling2_chat COMMAND test_inkling2_chat)

    add_executable(test_w105_lora_standby_b4_solo_cpu tests/test_w105_lora_standby_b4_solo_cpu.cpp)
    target_include_directories(test_w105_lora_standby_b4_solo_cpu PRIVATE ${NEFON_INCLUDE_DIRS})
    target_link_libraries(test_w105_lora_standby_b4_solo_cpu PRIVATE Threads::Threads)
    add_test(NAME test_w105_lora_standby_b4_solo_cpu COMMAND test_w105_lora_standby_b4_solo_cpu)

    add_executable(test_nemochonk_cpu tests/test_nemochonk_cpu.cpp)
    target_link_libraries(test_nemochonk_cpu PRIVATE nefon_core)
    add_test(NAME nemochonk_cpu COMMAND test_nemochonk_cpu)

    # CPU-only: Pillar #1 TurboChip v3 defaults + NEFON_NEMOCHONK_SPEC_ALWAYS_D0 gates.
    add_executable(test_turbov3_cpu tests/test_turbov3_cpu.cpp)
    target_include_directories(test_turbov3_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    if(NEFON_USE_HIP)
        target_include_directories(test_turbov3_cpu BEFORE PRIVATE ${NEFON_HIP_COMPAT_DIR})
        target_compile_definitions(test_turbov3_cpu PRIVATE NEFON_USE_HIP=1 __HIP_PLATFORM_AMD__=1)
        target_link_libraries(test_turbov3_cpu PRIVATE hip::host)
    else()
        target_link_libraries(test_turbov3_cpu PRIVATE CUDA::cudart)
    endif()
    add_test(NAME test_turbov3_cpu COMMAND test_turbov3_cpu)

    # CPU-only: Block-1 coalesced M-tiled transposed-B LoRA reference & loader parity.
    add_executable(test_block1_slot0_lora_cpu
        tests/test_block1_slot0_lora_cpu.cpp
        csrc/nemochonk/nemochonk_lora.cpp)
    target_include_directories(test_block1_slot0_lora_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_link_libraries(test_block1_slot0_lora_cpu PRIVATE Threads::Threads)
    add_test(NAME test_block1_slot0_lora_cpu COMMAND test_block1_slot0_lora_cpu)

    # CPU-only: Block-2 StreamIndex sizing invariants, sortable keys & Partition-Merge parity.
    add_executable(test_block2_stream_index_cpu tests/test_block2_stream_index_cpu.cpp)
    target_include_directories(test_block2_stream_index_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_block2_stream_index_cpu COMMAND test_block2_stream_index_cpu)

    # CPU-only: Block-3 Exact Union Verify (3A) & Trunk-Seeded MTP Candidate Union (3B).
    add_executable(test_block3_exact_union_cpu tests/test_block3_exact_union_cpu.cpp)
    target_include_directories(test_block3_exact_union_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_block3_exact_union_cpu COMMAND test_block3_exact_union_cpu)

    # CPU-only: Block-4A W-BALSA / RQ-BALSA / Page-BALSA / GVR verification suite.
    add_executable(test_block4_wbalsa_cpu tests/test_block4_wbalsa_cpu.cpp)
    target_include_directories(test_block4_wbalsa_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_block4_wbalsa_cpu COMMAND test_block4_wbalsa_cpu)

    # CPU-only: P2-A OP-Diag EXL3 FP32-base-shadow hot-swap verification suite.
    add_executable(test_opdiag_shadow_cpu tests/test_opdiag_shadow_cpu.cpp)
    target_include_directories(test_opdiag_shadow_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_opdiag_shadow_cpu COMMAND test_opdiag_shadow_cpu)

    # CPU-only: P2-C Session-Slots Stage-1 scheduler & CoW prefix tree stress suite.
    add_executable(test_session_scheduler_cpu tests/test_session_scheduler_cpu.cpp)
    target_include_directories(test_session_scheduler_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(test_session_scheduler_cpu PRIVATE Threads::Threads)
    add_test(NAME test_session_scheduler_cpu COMMAND test_session_scheduler_cpu)

    # CPU-only: Block-1B Single-Pass + Horizontal QKV LoRA reference & gating suite.
    add_executable(test_lora_singlepass_cpu tests/test_lora_singlepass_cpu.cpp)
    target_include_directories(test_lora_singlepass_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_lora_singlepass_cpu COMMAND test_lora_singlepass_cpu)

    # CPU-only: Block-1C 2-stage horizontal QKV + vertical 3-slot LoRA reference & gating suite.
    add_executable(test_lora_qkv_2stage_cpu tests/test_lora_qkv_2stage_cpu.cpp)
    target_include_directories(test_lora_qkv_2stage_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_lora_qkv_2stage_cpu COMMAND test_lora_qkv_2stage_cpu)

    # CPU-only: W3A-3 LongCtx4MController policy & non-aliasing orchestration suite.
    add_executable(test_longctx_4m_controller_cpu tests/test_longctx_4m_controller_cpu.cpp)
    target_include_directories(test_longctx_4m_controller_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_longctx_4m_controller_cpu COMMAND test_longctx_4m_controller_cpu)

    # CPU-only: Block-5 Homothetic + Layer-Allocated k & RELAY multi-hop replay suite.
    add_executable(test_block5_relay_k_alloc_cpu tests/test_block5_relay_k_alloc_cpu.cpp)
    target_include_directories(test_block5_relay_k_alloc_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_block5_relay_k_alloc_cpu COMMAND test_block5_relay_k_alloc_cpu)

    # CPU-only: Block-6A 4M+ native engine profile & indirect hot-slot table suite.
    add_executable(test_block6a_4m_native_cpu tests/test_block6a_4m_native_cpu.cpp)
    target_include_directories(test_block6a_4m_native_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_block6a_4m_native_cpu COMMAND test_block6a_4m_native_cpu)

    # CPU-only: Block-7A Delta-Seam W=32..128 & .mcard disjoint K_card heap suite.
    add_executable(test_block7a_deltaseam_mcard_cpu tests/test_block7a_deltaseam_mcard_cpu.cpp)
    target_include_directories(test_block7a_deltaseam_mcard_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_block7a_deltaseam_mcard_cpu COMMAND test_block7a_deltaseam_mcard_cpu)

    # CPU-only: Wave-3B Page-BALSA-64 certified pruning & indirect remap suite.
    add_executable(test_page_balsa64_cpu tests/test_page_balsa64_cpu.cpp)
    target_include_directories(test_page_balsa64_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_page_balsa64_cpu COMMAND test_page_balsa64_cpu)

    # CPU-only: Fast-Apply rolling 4-gram file-buffer drafter & lossless scheduler suite.
    add_executable(test_nemochonk_fast_apply_drafter tests/test_nemochonk_fast_apply_drafter.cpp)
    target_include_directories(test_nemochonk_fast_apply_drafter PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_nemochonk_fast_apply_drafter COMMAND test_nemochonk_fast_apply_drafter)

    # CPU-only: W14-1 Fast-Apply opt-in gate (NEFON_FAST_APPLY_DRAFT) + lazy drafter holder.
    add_executable(test_fast_apply_optin_cpu tests/test_fast_apply_optin_cpu.cpp)
    target_include_directories(test_fast_apply_optin_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_fast_apply_optin_cpu COMMAND test_fast_apply_optin_cpu)

    # CPU-only: Wave-4D Hybrid QKLT-K32 + WHT-V2 + R-QKLT KV codec & L1 sketch suite.
    add_executable(test_qklt_kv_cpu tests/test_qklt_kv_cpu.cpp)
    target_include_directories(test_qklt_kv_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_qklt_kv_cpu COMMAND test_qklt_kv_cpu)

    # CPU-only: Wave-4D K3 GDP-Left-Fold 0-LDS kernel CPU reference & toggle suite.
    add_executable(test_gdp_vgpr_fold_cpu tests/test_gdp_vgpr_fold_cpu.cpp)
    target_include_directories(test_gdp_vgpr_fold_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_gdp_vgpr_fold_cpu COMMAND test_gdp_vgpr_fold_cpu)

    # GPU parity (Audit2 A2): shipped GDP-fold kernel vs CPU reference (bit-exact)
    # and vs the H3 recurrence path (tolerance). Labelled "gpu" so CPU-safe
    # ctest -LE gpu excludes it; compiles here, runs only in the GPU gate.
    if(NEFON_USE_HIP)
        set_source_files_properties(tests/test_gdp_vgpr_fold_parity.cu PROPERTIES LANGUAGE HIP)
        add_executable(test_gdp_vgpr_fold_parity tests/test_gdp_vgpr_fold_parity.cu)
        target_link_libraries(test_gdp_vgpr_fold_parity PRIVATE nefon_core)
        add_test(NAME gdp_vgpr_fold_parity COMMAND test_gdp_vgpr_fold_parity)
        set_tests_properties(gdp_vgpr_fold_parity PROPERTIES LABELS "gpu")
    endif()

    # Audit2 A3: NFPCK v2 CLM packer Python contract test (drives the built binary).
    if(Python3_FOUND AND TARGET megaslot-clm-pack)
        add_test(NAME megaslot_clm_pack_py
                 COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_megaslot_clm_pack.py
                         $<TARGET_FILE:megaslot-clm-pack>)
    endif()

    # CPU-only: Wave-4D tombstone-journal HTTP/state bridge contract suite.
    add_executable(test_tombstone_http_cpu tests/test_tombstone_http_cpu.cpp)
    target_include_directories(test_tombstone_http_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_tombstone_http_cpu COMMAND test_tombstone_http_cpu)

    # CPU-only: Wave-4B Stein-MC-DSA (0B Global C_bar + 4B 16-Atom), YaRN-lnN & Coupled Beta-CDER.
    add_executable(test_mc_dsa_stein_cpu tests/test_mc_dsa_stein_cpu.cpp)
    target_include_directories(test_mc_dsa_stein_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_mc_dsa_stein_cpu COMMAND test_mc_dsa_stein_cpu)

    # CPU-only: Wave-4B Workstation-Safe 8M-10M Lazy 256K-Chunk DDR5 Pool, C=4 Ring & Hot-KV LRU.
    add_executable(test_lazy_kv_ring_cpu tests/test_lazy_kv_ring_cpu.cpp)
    target_include_directories(test_lazy_kv_ring_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_lazy_kv_ring_cpu COMMAND test_lazy_kv_ring_cpu)

    # CPU-only: Wave-4B Ghost Looper Hybrid Gate (6-Weight Bayes + Top-64 FD) & n+1 Frontier Verifier.
    add_executable(test_ghost_looper_gate_cpu tests/test_ghost_looper_gate_cpu.cpp)
    target_include_directories(test_ghost_looper_gate_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_ghost_looper_gate_cpu COMMAND test_ghost_looper_gate_cpu)

    # CPU-only: Wave-4C native 1M..8M addressing safety, budget policy & per-head alpha.
    add_executable(test_longctx_1m_cpu tests/test_longctx_1m_cpu.cpp)
    target_include_directories(test_longctx_1m_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_longctx_1m_cpu COMMAND test_longctx_1m_cpu)

    # CPU-only: Wave-4C Core v6 512K activation dump (CV6DUMP1) writer suite.
    add_executable(test_corev6_audit_dump_cpu tests/test_corev6_audit_dump_cpu.cpp)
    target_include_directories(test_corev6_audit_dump_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_corev6_audit_dump_cpu COMMAND test_corev6_audit_dump_cpu)

    # CPU-only: Wave-4C tombstone bitmap, hunk journal & DSA reverse attention index suite.
    add_executable(test_tombstone_journal_cpu tests/test_tombstone_journal_cpu.cpp)
    target_include_directories(test_tombstone_journal_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_tombstone_journal_cpu COMMAND test_tombstone_journal_cpu)

    # CPU-only: Wave-6 Workstation 8M Pageable-DDR5 WHT K4V2 + 32 MiB Pinned-Staging Bridge.
    add_executable(test_lazy_kv_bridge_cpu tests/test_lazy_kv_bridge_cpu.cpp)
    target_include_directories(test_lazy_kv_bridge_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_lazy_kv_bridge_cpu COMMAND test_lazy_kv_bridge_cpu)

    # CPU-only: Wave-6 OpticPak 756x756 Rank-64 Anchored Manifold Re-Entry & 208 MiB Streaming Planner.
    add_executable(test_opticpak_reentry_cpu tests/test_opticpak_reentry_cpu.cpp)
    target_include_directories(test_opticpak_reentry_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_opticpak_reentry_cpu COMMAND test_opticpak_reentry_cpu)

    # CPU-only: Wave-6B 4M-8M Zero-Kernel-Rewrite Slot-Indirection Adapter (Hot-KV LRU + W6-1 K_eff).
    add_executable(test_lazy_kv_slot_remap_cpu tests/test_lazy_kv_slot_remap_cpu.cpp)
    target_include_directories(test_lazy_kv_slot_remap_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_lazy_kv_slot_remap_cpu COMMAND test_lazy_kv_slot_remap_cpu)

    # CPU-only: Wave-6B OpticPak 276-Tensor Zero-Copy ViT Manifest, 2x2 PDF Pruner & Ref Forward.
    add_executable(test_opticpak_vit_cpu tests/test_opticpak_vit_cpu.cpp)
    target_include_directories(test_opticpak_vit_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_opticpak_vit_cpu COMMAND test_opticpak_vit_cpu)

    # CPU-only: Wave-6C Paket #5 InfGram Multi-Scale 4KiB Drafter, RCU Delta & Lossless Fixed-Share(1/T).
    add_executable(test_infgram_drafter_cpu tests/test_infgram_drafter_cpu.cpp)
    target_include_directories(test_infgram_drafter_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(test_infgram_drafter_cpu PRIVATE Threads::Threads)
    add_test(NAME test_infgram_drafter_cpu COMMAND test_infgram_drafter_cpu)

    # CPU-only: Wave-6C Deep Research #1 PERSIST v3 ThinkBrake, CGRS, MTP Anomaly & Beta-Mixture E-Value.
    add_executable(test_persist_early_exit_cpu tests/test_persist_early_exit_cpu.cpp)
    target_include_directories(test_persist_early_exit_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_persist_early_exit_cpu COMMAND test_persist_early_exit_cpu)

    # CPU-only: Wave-6D Deep Research #1 EDEN-Unbiased Drop-In WHT K4V2 (+512B V-Mean & K3V3).
    add_executable(test_eden_kv_cpu tests/test_eden_kv_cpu.cpp)
    target_include_directories(test_eden_kv_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_eden_kv_cpu COMMAND test_eden_kv_cpu)

    # CPU-only: Wave-6D Paket #5 Shared-Prefix FP16 GDP-H3 Pareto Planner & 6/5/4 lm_head Partitioner.
    add_executable(test_batch_pareto_cpu tests/test_batch_pareto_cpu.cpp)
    target_include_directories(test_batch_pareto_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_batch_pareto_cpu COMMAND test_batch_pareto_cpu)

    # CPU-only: Wave-6E Paket #6 Successor-Injection, SID-Cache 1-Lip KV-Dedup & Split-ORVQ 0-FN Pruner.
    add_executable(test_longctx_accel_cpu tests/test_longctx_accel_cpu.cpp)
    target_include_directories(test_longctx_accel_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_longctx_accel_cpu COMMAND test_longctx_accel_cpu)

    # CPU-only: Wave-7C Paket #5 INT8 LoRA Schema Validator, Gauge-Bal+WHT32 & K1s_int8 Ref.
    add_executable(test_lora_int8_cpu tests/test_lora_int8_cpu.cpp)
    target_include_directories(test_lora_int8_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_lora_int8_cpu COMMAND test_lora_int8_cpu)

    # CPU-only: Wave-7D Core-v7 K1s_int8 (sudot4/wmma_iu8) & 1-Dispatch 6/5/4 lm_head CPU Parity.
    add_executable(test_v7_rdna3_kernels_cpu tests/test_v7_rdna3_kernels_cpu.cpp)
    target_include_directories(test_v7_rdna3_kernels_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_v7_rdna3_kernels_cpu COMMAND test_v7_rdna3_kernels_cpu)

    # GPU parity (Wave-7E #2): standalone RX 7900 XTX parity target for Core-v7
    # K1s_int8 (sudot4 / wmma_iu8) & 1-dispatch 6/5/4 lm_head. Links
    # nemochonk_v7_rdna3_kernels.cu directly (does not link nefon_core).
    if(NEFON_USE_HIP)
        set_source_files_properties(
            tests/test_v7_rdna3_gpu_parity.cu
            csrc/nemochonk/nemochonk_v7_rdna3_kernels.cu
            PROPERTIES LANGUAGE HIP)
        add_executable(test_v7_rdna3_gpu_parity
            tests/test_v7_rdna3_gpu_parity.cu)
        target_include_directories(test_v7_rdna3_gpu_parity PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include/hip_compat
            ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_compile_definitions(test_v7_rdna3_gpu_parity PRIVATE
            NEFON_USE_HIP=1 __HIP_PLATFORM_AMD__=1 NEFON_V7_PARITY_LINK_NEFON_CORE=1)
        target_link_libraries(test_v7_rdna3_gpu_parity PRIVATE nefon_core hip::host)
        add_test(NAME v7_rdna3_gpu_parity COMMAND test_v7_rdna3_gpu_parity)
        set_tests_properties(v7_rdna3_gpu_parity PROPERTIES LABELS "gpu")
    endif()

    # CPU-only: Wave-23 Breakthrough B 8M Tiled Union Sparse-Gather Staging.
    add_executable(test_pageable_tiled_gather tests/test_pageable_tiled_gather.cpp)
    target_include_directories(test_pageable_tiled_gather PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(test_pageable_tiled_gather PRIVATE Threads::Threads)
    add_test(NAME test_pageable_tiled_gather COMMAND test_pageable_tiled_gather)

    # CPU-only: Wave-7D Paket #6 SpecFork-GDP 7-Slot 2-Branch Lossless Verifier & EMA Auto-Shutoff.
    add_executable(test_specfork_gdp_cpu tests/test_specfork_gdp_cpu.cpp)
    target_include_directories(test_specfork_gdp_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_specfork_gdp_cpu COMMAND test_specfork_gdp_cpu)

    # CPU-only: Wave-7D Unified 1M-8M Runtime Pipeline Bridge (EDEN + Lazy-KV + SID + SuccessorInj).
    add_executable(test_8m_runtime_bridge_cpu tests/test_8m_runtime_bridge_cpu.cpp)
    target_include_directories(test_8m_runtime_bridge_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_8m_runtime_bridge_cpu COMMAND test_8m_runtime_bridge_cpu)

    # CPU-only: Wave-7D Paket #6 Superblock-4096 MoE Sorter, Layer-Stream H2D, DIG-MTP & Preflight Doctor.
    add_executable(test_prefill_planner_cpu tests/test_prefill_planner_cpu.cpp)
    target_include_directories(test_prefill_planner_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_prefill_planner_cpu COMMAND test_prefill_planner_cpu)

    # CPU-only: Wave-7F Tiered 6/5/4 lm_head Quantizer, Bit-Exact Packer & Bijection Verifier.
    add_executable(test_lm_head_654_cpu tests/test_lm_head_654_cpu.cpp)
    target_include_directories(test_lm_head_654_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_lm_head_654_cpu COMMAND test_lm_head_654_cpu)

    # CPU-only: Wave-7F Core-v6/v7 Superblock-4096 MoE Dispatch & SpecFork-GDP 7-Slot Adapter.
    add_executable(test_superblock_router_cpu tests/test_superblock_router_cpu.cpp)
    target_include_directories(test_superblock_router_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_superblock_router_cpu COMMAND test_superblock_router_cpu)

    # CPU-only: Wave-7G Paket #7 P4 / Packet #14 P1 Adaptive MTP Draft Length K*(alpha) Controller.
    add_executable(test_adaptive_mtp_k_cpu tests/test_adaptive_mtp_k_cpu.cpp)
    target_include_directories(test_adaptive_mtp_k_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_adaptive_mtp_k_cpu COMMAND test_adaptive_mtp_k_cpu)

    # CPU-only: Wave-7H Continuous Multi-Sequence (B=4/8, M=1) Batch Scheduler & Slot Table.
    add_executable(test_batch_scheduler_cpu tests/test_batch_scheduler_cpu.cpp)
    target_include_directories(test_batch_scheduler_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_batch_scheduler_cpu COMMAND test_batch_scheduler_cpu)

    # CPU-only: Wave-8A Multi-Sequence (B=8, M=1) Engine Batch Adapter & GDP State Bank.
    add_executable(test_batch_engine_adapter_cpu tests/test_batch_engine_adapter_cpu.cpp)
    target_include_directories(test_batch_engine_adapter_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_batch_engine_adapter_cpu COMMAND test_batch_engine_adapter_cpu)

    # CPU-only: Wave-8C PF-3 Wide Key-Outer StreamIndex, Adaptive PCA 0-FN & M=64 Tile-Union FA2.
    add_executable(test_pca_dsa_prefill_cpu tests/test_pca_dsa_prefill_cpu.cpp)
    target_include_directories(test_pca_dsa_prefill_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_pca_dsa_prefill_cpu COMMAND test_pca_dsa_prefill_cpu)

    # CPU-only: Wave-9A PF-9 D1 2-Pass Coarse-to-Fine Prefill (3-Hop Bridge & Fail-Closed Gate).
    add_executable(test_2pass_prefill_cpu tests/test_2pass_prefill_cpu.cpp)
    target_include_directories(test_2pass_prefill_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_2pass_prefill_cpu COMMAND test_2pass_prefill_cpu)

    # CPU-only: Wave-9A PF-6 0B DP-MTP Tree, Rank-r WY Delta & Online Loop e-Process.
    add_executable(test_dp_mtp_tree_cpu tests/test_dp_mtp_tree_cpu.cpp)
    target_include_directories(test_dp_mtp_tree_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_dp_mtp_tree_cpu COMMAND test_dp_mtp_tree_cpu)

    # CPU-only: Wave-9B R10-1 P4 Bit-Exact gfx1100 v_sad_hi_u8 & Optimal 6-ds_bpermute Zero-LDS.
    add_executable(test_exl3_gfx1100_bitexact_cpu tests/test_exl3_gfx1100_bitexact_cpu.cpp)
    target_include_directories(test_exl3_gfx1100_bitexact_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_exl3_gfx1100_bitexact_cpu COMMAND test_exl3_gfx1100_bitexact_cpu)

    # CPU-only: Wave-9B R10-3 7.26x Lossless .clm v2 Zstd-3 Framed Container & Dedup.
    add_executable(test_clm_zstd_cpu tests/test_clm_zstd_cpu.cpp)
    target_include_directories(test_clm_zstd_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(test_clm_zstd_cpu PRIVATE ${CMAKE_DL_LIBS})
    add_test(NAME test_clm_zstd_cpu COMMAND test_clm_zstd_cpu)

    # CPU-only: Wave-9B R10-6 100M-Token Zero-Forget Memory Algebra & CRDT Tombstones.
    add_executable(test_memory_algebra_100m_cpu tests/test_memory_algebra_100m_cpu.cpp)
    target_include_directories(test_memory_algebra_100m_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_memory_algebra_100m_cpu COMMAND test_memory_algebra_100m_cpu)

    # CPU-only: Wave-9B R10-3/4 PrefixDiskSpill 9x Zstd-1/Dead-Zero Elision, Stale FP Pruner & Parallel Boot.
    add_executable(test_prefix_disk_spill_opt_cpu
        tests/test_prefix_disk_spill_opt_cpu.cpp
        csrc/runtime/prefix_disk_spill.cpp)
    target_include_directories(test_prefix_disk_spill_opt_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_link_libraries(test_prefix_disk_spill_opt_cpu PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
    add_test(NAME test_prefix_disk_spill_opt_cpu COMMAND test_prefix_disk_spill_opt_cpu)

    # CPU-only: Wave-8C PF-2 C*=16 T-only Split-FP16-3 GDP-H3 Block-WY WMMA CPU Reference & Parity.
    add_executable(test_gdp_wy_wmma_cpu tests/test_gdp_wy_wmma_cpu.cpp)
    target_include_directories(test_gdp_wy_wmma_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_gdp_wy_wmma_cpu COMMAND test_gdp_wy_wmma_cpu)

    # CPU-only: Wave-12A Megapaket #8 P3-D Ryzen 9 7950X3D AVX-512 VNNI 0-FN SID-Cache 8M Indexer.
    add_executable(test_avx512_indexer_cpu tests/test_avx512_indexer_cpu.cpp)
    target_include_directories(test_avx512_indexer_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64" AND (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang"))
        target_compile_options(test_avx512_indexer_cpu PRIVATE -march=native)
    endif()
    target_link_libraries(test_avx512_indexer_cpu PRIVATE Threads::Threads)
    add_test(NAME test_avx512_indexer_cpu COMMAND test_avx512_indexer_cpu)

    # CPU-only: Wave-12A Modell Gap-C 28KiB MoE Router-Thermo Overlay & Packet #15 Specialist Gate.
    add_executable(test_router_thermo_cpu tests/test_router_thermo_cpu.cpp)
    target_include_directories(test_router_thermo_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_router_thermo_cpu COMMAND test_router_thermo_cpu)

    # CPU-only: Wave-14 Modell DFly2.1-Lite (156.2 MiB Block-8) & IndexPool-4x (-768 MiB @ 1M, 0-FN max-pool).
    add_executable(test_dfly21_indexpool_cpu tests/test_dfly21_indexpool_cpu.cpp)
    target_include_directories(test_dfly21_indexpool_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_dfly21_indexpool_cpu COMMAND test_dfly21_indexpool_cpu)

    # CPU-only: Wave-14 Paket #10 P10-3 Alt C/B Ryzen 9 7950X3D AVX-512 8L Sparse MQA (0.767 ms @ 8M!) & HotKvDeltaPlanner.
    add_executable(test_avx512_sparse_mqa_cpu tests/test_avx512_sparse_mqa_cpu.cpp)
    target_include_directories(test_avx512_sparse_mqa_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64" AND (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang"))
        target_compile_options(test_avx512_sparse_mqa_cpu PRIVATE -march=native)
    endif()
    target_link_libraries(test_avx512_sparse_mqa_cpu PRIVATE Threads::Threads)
    add_test(NAME test_avx512_sparse_mqa_cpu COMMAND test_avx512_sparse_mqa_cpu)

    # CPU-only: Wave-15 Opus 5.6 K1 Fused EXL3-WMMA MoE Prefill & W2 2^-3/2^6 Overflow Safety.
    add_executable(test_opus_k1_moe_wmma_cpu tests/test_opus_k1_moe_wmma_cpu.cpp)
    target_include_directories(test_opus_k1_moe_wmma_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_opus_k1_moe_wmma_cpu COMMAND test_opus_k1_moe_wmma_cpu)

    # CPU-only: Wave-15 Opus 5.6 K2 INT4-WMMA DSA Prefill Scan & Warm Threshold.
    add_executable(test_opus_k2_int4_scan_cpu tests/test_opus_k2_int4_scan_cpu.cpp)
    target_include_directories(test_opus_k2_int4_scan_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_opus_k2_int4_scan_cpu COMMAND test_opus_k2_int4_scan_cpu)

    # CPU-only: Wave-15 Opus 5.6 K3 Fused Wide-Res + RMSNorm + suh + WHT-128.
    add_executable(test_opus_k3_fused_norm_wht_cpu tests/test_opus_k3_fused_norm_wht_cpu.cpp)
    target_include_directories(test_opus_k3_fused_norm_wht_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_opus_k3_fused_norm_wht_cpu COMMAND test_opus_k3_fused_norm_wht_cpu)

    # CPU-only: Wave-15 Opus 5.6 15-Subset-Norm 0-FN, 8M Index-Speculation, KKT VRAM & W2 Rescaler.
    add_executable(test_opus_prefill_bridge_cpu tests/test_opus_prefill_bridge_cpu.cpp)
    target_include_directories(test_opus_prefill_bridge_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_opus_prefill_bridge_cpu COMMAND test_opus_prefill_bridge_cpu)

    # CPU-only: Wave-3B GDP-H3 chunkwise WY shadow-slot recurrence suite.
    add_executable(test_gdp_wy_shadow_cpu tests/test_gdp_wy_shadow_cpu.cpp)
    target_include_directories(test_gdp_wy_shadow_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_gdp_wy_shadow_cpu COMMAND test_gdp_wy_shadow_cpu)

    # CPU-only: Wave-4A DeltaSeam (NMDSEAM1) & isolated .mcard HTTP service suite.
    add_executable(test_deltaseam_service_cpu tests/test_deltaseam_service_cpu.cpp)
    target_include_directories(test_deltaseam_service_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_link_libraries(test_deltaseam_service_cpu PRIVATE Threads::Threads)
    add_test(NAME test_deltaseam_service_cpu COMMAND test_deltaseam_service_cpu)

    # CPU-only: Block-1D fused clamped-ReLU2 & vec4 Runtime LoRA reference suite.
    add_executable(test_block1d_lora_fused_cpu tests/test_block1d_lora_fused_cpu.cpp)
    target_include_directories(test_block1d_lora_fused_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_block1d_lora_fused_cpu COMMAND test_block1d_lora_fused_cpu)

    # CPU-only: Pillar #2 .mslot hashed GPU-arena cache (fingerprint, reloc, corruption, atomic write).
    add_executable(test_mslot_arena_cache tests/test_mslot_arena_cache.cpp)
    target_include_directories(test_mslot_arena_cache PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    if(NEFON_USE_HIP)
        target_include_directories(test_mslot_arena_cache BEFORE PRIVATE ${NEFON_HIP_COMPAT_DIR})
        target_compile_definitions(test_mslot_arena_cache PRIVATE NEFON_USE_HIP=1 __HIP_PLATFORM_AMD__=1)
        target_link_libraries(test_mslot_arena_cache PRIVATE hip::host Threads::Threads OpenMP::OpenMP_CXX)
    else()
        target_link_libraries(test_mslot_arena_cache PRIVATE CUDA::cudart Threads::Threads OpenMP::OpenMP_CXX)
    endif()
    add_test(NAME test_mslot_arena_cache COMMAND test_mslot_arena_cache)

    # CPU-only Sprint A runtime hardening (streaming catch, TurnGate timeout, 32-worker pool,
    # Host/Origin CORS, API key exemption, LiveSessionMonitor, attribution header, UI v4.1).
    add_executable(test_sprint_a_hardening tests/test_sprint_a_hardening.cpp)
    target_link_libraries(test_sprint_a_hardening PRIVATE nefon_core)
    add_test(NAME sprint_a_hardening COMMAND test_sprint_a_hardening)

    # CPU-only Sprint B cache core (Design B/C/D, 40k spill shrink, EffortLog 30k,
    # ResidentMap, ParkedSession policy, workspace .clm scope, pinned LoRA, preemptible warm).
    add_executable(test_sprint_b_cache_core tests/test_sprint_b_cache_core.cpp)
    target_link_libraries(test_sprint_b_cache_core PRIVATE nefon_core)
    add_test(NAME sprint_b_cache_core COMMAND test_sprint_b_cache_core)

    # CPU-only Sprint C UX, telemetry & config (PrefixXray, latched breakers, active_ctl CAS,
    # capped SSE, live RuntimeConfig, daily ledger, CLM hunk ingest, GPU telemetry bridge).
    add_executable(test_sprint_c_ux_and_config tests/test_sprint_c_ux_and_config.cpp)
    target_link_libraries(test_sprint_c_ux_and_config PRIVATE nefon_core)
    add_test(NAME sprint_c_ux_and_config COMMAND test_sprint_c_ux_and_config)

    # CPU-only Pillar #3 (3-slot LoRA, 128 MiB hot-pool, Slot 0 HTTP, 992..995 mask)
    # and Stage M1 (--no-web-ui, hybrid/cap effort, PriorityTurnGate aging/preemption, UI chunks).
    add_executable(test_pillar3_and_m1 tests/test_pillar3_and_m1.cpp)
    target_link_libraries(test_pillar3_and_m1 PRIVATE nefon_core)
    target_compile_definitions(test_pillar3_and_m1 PRIVATE
        NEFON_WEB_UI_HPP_PATH="${CMAKE_CURRENT_SOURCE_DIR}/include/web_ui.hpp")
    add_test(NAME pillar3_and_m1 COMMAND test_pillar3_and_m1)

    # Phase 2B/3 unified 2-tier .clm sidecar (suffix-spec + counterfactual logit memory, CPU).
    add_executable(test_nemochonk_clm tests/test_nemochonk_clm.cpp)
    target_link_libraries(test_nemochonk_clm PRIVATE nefon_core)
    add_test(NAME nemochonk_clm COMMAND test_nemochonk_clm)

    add_executable(test_nemochonk_decensor_cpu tests/test_nemochonk_decensor_cpu.cpp)
    target_link_libraries(test_nemochonk_decensor_cpu PRIVATE nefon_core)
    add_test(NAME nemochonk_decensor_cpu COMMAND test_nemochonk_decensor_cpu)

    add_executable(test_nemochonk_q4_trunk_cpu tests/test_nemochonk_q4_trunk_cpu.cpp)
    target_include_directories(test_nemochonk_q4_trunk_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(test_nemochonk_q4_trunk_cpu PRIVATE OpenMP::OpenMP_CXX)
    add_test(NAME nemochonk_q4_trunk_cpu COMMAND test_nemochonk_q4_trunk_cpu)

    # -----------------------------------------------------------------------
    # Standalone CPU-only LongCtx / L3 / Spec / GDP unit tests (0% GPU)
    # -----------------------------------------------------------------------
    add_executable(test_deepconf_unit tests/test_deepconf_unit.cpp)
    target_include_directories(test_deepconf_unit PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_deepconf_unit COMMAND test_deepconf_unit)

    add_executable(test_vcache_wave2_unit tests/test_vcache_wave2_unit.cpp)
    target_include_directories(test_vcache_wave2_unit PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64" AND (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang"))
        target_compile_options(test_vcache_wave2_unit PRIVATE -march=native)
    endif()
    target_link_libraries(test_vcache_wave2_unit PRIVATE Threads::Threads)
    add_test(NAME test_vcache_wave2_unit COMMAND test_vcache_wave2_unit)

    add_executable(test_online_draft_ttt_bench tests/test_online_draft_ttt_bench.cpp)
    target_include_directories(test_online_draft_ttt_bench PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(test_online_draft_ttt_bench PRIVATE Threads::Threads)
    add_test(NAME test_online_draft_ttt_bench COMMAND test_online_draft_ttt_bench)

    add_executable(test_hashneedle_copyguard_unit tests/test_hashneedle_copyguard_unit.cpp)
    target_include_directories(test_hashneedle_copyguard_unit PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_hashneedle_copyguard_unit COMMAND test_hashneedle_copyguard_unit)

    add_executable(test_qfold_indexer_cpu tests/test_qfold_indexer_cpu.cpp)
    target_include_directories(test_qfold_indexer_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_qfold_indexer_cpu COMMAND test_qfold_indexer_cpu)

    add_executable(test_eg_looper_unit tests/test_eg_looper_unit.cpp)
    target_include_directories(test_eg_looper_unit PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_eg_looper_unit COMMAND test_eg_looper_unit)

    add_executable(test_fps_lens_spec_unit tests/test_fps_lens_spec_unit.cpp)
    target_include_directories(test_fps_lens_spec_unit PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_fps_lens_spec_unit COMMAND test_fps_lens_spec_unit)

    add_executable(test_gdp_forktree_unit tests/test_gdp_forktree_unit.cpp)
    target_include_directories(test_gdp_forktree_unit PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64" AND (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang"))
        target_compile_options(test_gdp_forktree_unit PRIVATE -march=native)
    endif()
    add_test(NAME test_gdp_forktree_unit COMMAND test_gdp_forktree_unit)

    add_executable(test_gdp_gate_strider_unit tests/test_gdp_gate_strider_unit.cpp)
    target_include_directories(test_gdp_gate_strider_unit PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_gdp_gate_strider_unit COMMAND test_gdp_gate_strider_unit)

    add_executable(test_uki_freekv_clock_unit tests/test_uki_freekv_clock_unit.cpp)
    target_include_directories(test_uki_freekv_clock_unit PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(test_uki_freekv_clock_unit PRIVATE Threads::Threads)
    add_test(NAME test_uki_freekv_clock_unit COMMAND test_uki_freekv_clock_unit)

    add_executable(test_mall_w1w2_cpu tests/test_mall_w1w2_cpu.cpp)
    target_include_directories(test_mall_w1w2_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_mall_w1w2_cpu COMMAND test_mall_w1w2_cpu)

    add_executable(test_longctx_8m_hub_unit tests/test_longctx_8m_hub_unit.cpp)
    target_include_directories(test_longctx_8m_hub_unit PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64" AND (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang"))
        target_compile_options(test_longctx_8m_hub_unit PRIVATE -march=native)
    endif()
    target_link_libraries(test_longctx_8m_hub_unit PRIVATE Threads::Threads)
    add_test(NAME test_longctx_8m_hub_unit COMMAND test_longctx_8m_hub_unit)

    add_executable(test_cls_v2_and_ttt_unit tests/test_cls_v2_and_ttt_unit.cpp)
    target_include_directories(test_cls_v2_and_ttt_unit PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64" AND (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang"))
        target_compile_options(test_cls_v2_and_ttt_unit PRIVATE -march=native)
    endif()
    target_link_libraries(test_cls_v2_and_ttt_unit PRIVATE Threads::Threads)
    add_test(NAME test_cls_v2_and_ttt_unit COMMAND test_cls_v2_and_ttt_unit)

    add_executable(test_mflashkv_unit tests/test_mflashkv_unit.cpp)
    target_include_directories(test_mflashkv_unit PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64" AND (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang"))
        target_compile_options(test_mflashkv_unit PRIVATE -march=native)
    endif()
    target_link_libraries(test_mflashkv_unit PRIVATE Threads::Threads)
    add_test(NAME test_mflashkv_unit COMMAND test_mflashkv_unit)

    add_executable(test_dfly21_drafter_unit tests/test_dfly21_drafter_unit.cpp)
    target_include_directories(test_dfly21_drafter_unit PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(test_dfly21_drafter_unit PRIVATE Threads::Threads)
    add_test(NAME test_dfly21_drafter_unit COMMAND test_dfly21_drafter_unit)

    add_executable(test_wp11_12_frontiers_unit tests/test_wp11_12_frontiers_unit.cpp)
    target_include_directories(test_wp11_12_frontiers_unit PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(test_wp11_12_frontiers_unit PRIVATE Threads::Threads)
    add_test(NAME test_wp11_12_frontiers_unit COMMAND test_wp11_12_frontiers_unit)

    add_executable(test_causal_bucket_indexer_unit tests/test_causal_bucket_indexer_unit.cpp)
    target_include_directories(test_causal_bucket_indexer_unit PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64" AND (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang"))
        target_compile_options(test_causal_bucket_indexer_unit PRIVATE -march=native)
    endif()
    target_link_libraries(test_causal_bucket_indexer_unit PRIVATE Threads::Threads)
    add_test(NAME test_causal_bucket_indexer_unit COMMAND test_causal_bucket_indexer_unit)

    # CPU-only: CH-DSG (ContextByteTrie + LiveByteSAM) & LiveTokenSAM SpecDec suite.
    add_executable(test_ch_dsg_sam_cpu tests/test_ch_dsg_sam_cpu.cpp)
    target_include_directories(test_ch_dsg_sam_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_ch_dsg_sam_cpu COMMAND test_ch_dsg_sam_cpu)

    # CPU-only: Wave-57B mixed-rank per-module LoRA scaling & INT8 cassette loader parity.
    add_executable(test_cassette_mixed_rank_and_int8_cpu
        tests/test_cassette_mixed_rank_and_int8_cpu.cpp
        csrc/nemochonk/nemochonk_lora.cpp)
    target_include_directories(test_cassette_mixed_rank_and_int8_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_link_libraries(test_cassette_mixed_rank_and_int8_cpu PRIVATE Threads::Threads)
    add_test(NAME test_cassette_mixed_rank_and_int8_cpu COMMAND test_cassette_mixed_rank_and_int8_cpu)

    # CPU-only: Wave-57B atomic tool-pin Block-0 prefix stability across multi-round tool turns.
    add_executable(test_atomic_tool_pin_prefix_stability_cpu
        tests/test_atomic_tool_pin_prefix_stability_cpu.cpp)
    target_include_directories(test_atomic_tool_pin_prefix_stability_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_atomic_tool_pin_prefix_stability_cpu COMMAND test_atomic_tool_pin_prefix_stability_cpu)

    # CPU-only: Wave-58 T-WMMA-PKB128, DH16+256 OOV Symbol Graft & parent[8] GDP-H3 tree-verify math.
    add_executable(test_twmma_pkb128_and_dh16_graft_cpu
        tests/test_twmma_pkb128_and_dh16_graft_cpu.cpp)
    target_include_directories(test_twmma_pkb128_and_dh16_graft_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_twmma_pkb128_and_dh16_graft_cpu COMMAND test_twmma_pkb128_and_dh16_graft_cpu)

    # CPU-only: Wave-58 V4 same-step Commit/Ghost speed bridges (loader & math reference).
    add_executable(test_v4_speed_bridges_cpu
        tests/test_v4_speed_bridges_cpu.cpp)
    target_include_directories(test_v4_speed_bridges_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_v4_speed_bridges_cpu COMMAND test_v4_speed_bridges_cpu)

    # CPU-only: Wave-58 tree pruner & CH-DSG planner invariants.
    add_executable(test_w58_tree_pruner_chdsg_cpu
        tests/test_w58_tree_pruner_chdsg_cpu.cpp)
    target_include_directories(test_w58_tree_pruner_chdsg_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_w58_tree_pruner_chdsg_cpu COMMAND test_w58_tree_pruner_chdsg_cpu)

    # CPU-only: Wave-58 DSA LiteTopK union selector parity.
    add_executable(test_dsa_litetopk_union_cpu
        tests/test_dsa_litetopk_union_cpu.cpp)
    target_include_directories(test_dsa_litetopk_union_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_dsa_litetopk_union_cpu COMMAND test_dsa_litetopk_union_cpu)

    # CPU-only: Wave-58 multi-CTA MoE expert plan builder parity.
    add_executable(test_w58_moe_plan_multicta_cpu
        tests/test_w58_moe_plan_multicta_cpu.cpp)
    target_include_directories(test_w58_moe_plan_multicta_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_w58_moe_plan_multicta_cpu COMMAND test_w58_moe_plan_multicta_cpu)

    # CPU-only: Wave-59 blueprint planners (header-only, HIP-free). Registered here so ctest covers
    # them; all four were already in the tree as untracked sources (AGSpec SAM, SinkLoop affine,
    # workspace trie automaton, Radeon Pro VII dual-GPU plan) plus the W50/Wave-59C GSK slab planner.
    add_executable(test_agspec_sam_cpu tests/test_agspec_sam_cpu.cpp)
    target_include_directories(test_agspec_sam_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_agspec_sam_cpu COMMAND test_agspec_sam_cpu)

    add_executable(test_sinkloop_affine_cpu tests/test_sinkloop_affine_cpu.cpp)
    target_include_directories(test_sinkloop_affine_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_sinkloop_affine_cpu COMMAND test_sinkloop_affine_cpu)

    add_executable(test_trie_automaton_cpu tests/test_trie_automaton_cpu.cpp)
    target_include_directories(test_trie_automaton_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(test_trie_automaton_cpu PRIVATE Threads::Threads)
    add_test(NAME test_trie_automaton_cpu COMMAND test_trie_automaton_cpu)

    add_executable(test_pro7_dual_gpu_plan_cpu tests/test_pro7_dual_gpu_plan_cpu.cpp)
    target_include_directories(test_pro7_dual_gpu_plan_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(test_pro7_dual_gpu_plan_cpu PRIVATE Threads::Threads)
    add_test(NAME test_pro7_dual_gpu_plan_cpu COMMAND test_pro7_dual_gpu_plan_cpu)

    # CPU-only: W50 GSK double-buffered slab planner + W49A Hot-VRAM tier sizing + Wave-59 registry entries.
    add_executable(test_gsk_slab_plan_cpu tests/test_gsk_slab_plan_cpu.cpp)
    target_include_directories(test_gsk_slab_plan_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_gsk_slab_plan_cpu COMMAND test_gsk_slab_plan_cpu)

    # CPU-only: Wave-64 Track 1 Full-WMMA BT=32 GDP-H3 Block-WY CPU parity vs FP64 recurrence.
    add_executable(test_w64_gdp_wy_wmma_bt32_cpu tests/test_w64_gdp_wy_wmma_bt32_cpu.cpp)
    target_include_directories(test_w64_gdp_wy_wmma_bt32_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_w64_gdp_wy_wmma_bt32_cpu COMMAND test_w64_gdp_wy_wmma_bt32_cpu)

    # CPU-only: Wave-64 Track 5 Dinkelbach Wave-63 planner + AGSPEC-SAM 8K + 2-occ + backoff + MTP splice.
    add_executable(test_w64_planner_sam8k_cpu tests/test_w64_planner_sam8k_cpu.cpp)
    target_include_directories(test_w64_planner_sam8k_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_w64_planner_sam8k_cpu COMMAND test_w64_planner_sam8k_cpu)

    # CPU-only: Wave-65 Track 3 real V4 3x1 loop, effort policy, LC SiLU, DC, DH16 recycling & async FP16 TTT ring.
    add_executable(test_w65_v4_real_loop_and_recycling_cpu tests/test_w65_v4_real_loop_and_recycling_cpu.cpp)
    target_include_directories(test_w65_v4_real_loop_and_recycling_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(test_w65_v4_real_loop_and_recycling_cpu PRIVATE Threads::Threads)
    add_test(NAME test_w65_v4_real_loop_and_recycling_cpu COMMAND test_w65_v4_real_loop_and_recycling_cpu)

    # CPU-only: Wave-65 Track 4 Opus #18 READONLY_GHOST M>1 ring-slot & EXPERT_TOPP weight-order parity.
    add_executable(test_w65_opus18_ghost_topp_cpu tests/test_w65_opus18_ghost_topp_cpu.cpp)
    target_include_directories(test_w65_opus18_ghost_topp_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_w65_opus18_ghost_topp_cpu COMMAND test_w65_opus18_ghost_topp_cpu)

    # CPU-only: Wave-66 Spec-Dec M1 leak & adaptive MTP-K / evict planner checks.
    add_executable(test_w66_specdec_m1_leak_cpu tests/test_w66_specdec_m1_leak_cpu.cpp)
    target_include_directories(test_w66_specdec_m1_leak_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_w66_specdec_m1_leak_cpu COMMAND test_w66_specdec_m1_leak_cpu)

    # CPU-only: Wave-66 prefill slab planner & hoists checks.
    add_executable(test_w66_prefill_slab_and_hoists_cpu tests/test_w66_prefill_slab_and_hoists_cpu.cpp)
    target_include_directories(test_w66_prefill_slab_and_hoists_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_w66_prefill_slab_and_hoists_cpu COMMAND test_w66_prefill_slab_and_hoists_cpu)

    # CPU-only: Wave-67A Track 3 AQL replay compiler/validator/ring emitter.
    add_executable(test_w67_aql_replay_cpu
        tests/test_w67_aql_replay_cpu.cpp
        csrc/nemochonk/nemochonk_aql_replay.cpp)
    target_include_directories(test_w67_aql_replay_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_w67_aql_replay_cpu COMMAND test_w67_aql_replay_cpu)

    # CPU-only: native-linux pack / A barrier elision (signature parsing, group rule, device-global guard).
    add_executable(test_w142_b_deltakv_2q_cache_cpu tests/test_w142_b_deltakv_2q_cache_cpu.cpp)
    target_include_directories(test_w142_b_deltakv_2q_cache_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_w142_b_deltakv_2q_cache_cpu COMMAND test_w142_b_deltakv_2q_cache_cpu)

    add_executable(test_graph_any_order_cpu tests/test_graph_any_order_cpu.cpp)
    target_include_directories(test_graph_any_order_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_graph_any_order_cpu COMMAND test_graph_any_order_cpu ${CMAKE_CURRENT_SOURCE_DIR})

    # CPU-only: native-linux pack / J residual update as the tail of a projection (graph pass, row code against the old kernel).
    add_executable(test_graph_tail_fusion_cpu tests/test_graph_tail_fusion_cpu.cpp)
    target_include_directories(test_graph_tail_fusion_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_graph_tail_fusion_cpu COMMAND test_graph_tail_fusion_cpu)
    add_executable(test_wide_res_rows_cpu tests/test_wide_res_rows_cpu.cpp)
    target_include_directories(test_wide_res_rows_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_options(test_wide_res_rows_cpu PRIVATE -Wno-unknown-pragmas)
    add_test(NAME test_wide_res_rows_cpu COMMAND test_wide_res_rows_cpu)

    # CPU-only: native-linux pack / L LoRA as the tail of a projection (graph pass, new device code against the old kernels, about 20 s).
    add_executable(test_graph_lora_fusion_cpu tests/test_graph_lora_fusion_cpu.cpp)
    target_include_directories(test_graph_lora_fusion_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_graph_lora_fusion_cpu COMMAND test_graph_lora_fusion_cpu)
    add_executable(test_lora_rows_cpu tests/test_lora_rows_cpu.cpp)
    target_include_directories(test_lora_rows_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_options(test_lora_rows_cpu PRIVATE -Wno-unknown-pragmas -fno-strict-aliasing -ffp-contract=off)
    add_test(NAME test_lora_rows_cpu COMMAND test_lora_rows_cpu ${CMAKE_CURRENT_SOURCE_DIR})

    # CPU-only: Wave-74 Track A (Arg::Fp24Planes, Patch J argmax(base_level), V4 tau==0, fused decensor+wide_res).
    add_executable(test_w74_v4_tail_cpu tests/test_w74_v4_tail_cpu.cpp)
    target_include_directories(test_w74_v4_tail_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    target_compile_options(test_w74_v4_tail_cpu PRIVATE -Wno-unknown-pragmas)
    add_test(NAME test_w74_v4_tail_cpu COMMAND test_w74_v4_tail_cpu)

    # CPU-only: Wave-74 Track B (EXL3 mul1 u16 hash, lm_head_654 dot2, GDP bias-free 4b, 5b full-wave, settings_registry).
    add_executable(test_w74_exl3_lmhead_cpu tests/test_w74_exl3_lmhead_cpu.cpp)
    target_include_directories(test_w74_exl3_lmhead_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_w74_exl3_lmhead_cpu COMMAND test_w74_exl3_lmhead_cpu)

    # CPU-only: Wave-75 Track 1 (Arg::W363Fp8, cnt-desc warp sort, W1 V2 s_x swizzle, DSA MQA exp2f par).
    add_executable(test_w75_moe_mqa_w363_cpu tests/test_w75_moe_mqa_w363_cpu.cpp)
    target_include_directories(test_w75_moe_mqa_w363_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_w75_moe_mqa_w363_cpu COMMAND test_w75_moe_mqa_w363_cpu)

    # CPU-only: Wave-75 Track 2 (B1 RO guard, P1-A/B/C/E native pin, D-B graphs, S-0 rollback, Schnellspur V4 Route A, 8-thread SID).
    add_executable(test_w75_longctx_v4_ss_cpu tests/test_w75_longctx_v4_ss_cpu.cpp)
    target_include_directories(test_w75_longctx_v4_ss_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(test_w75_longctx_v4_ss_cpu PRIVATE Threads::Threads)
    add_test(NAME test_w75_longctx_v4_ss_cpu COMMAND test_w75_longctx_v4_ss_cpu)

    # CPU-only: Wave-75 Neon #2 0-FN WMMA/BF16/Opus-K2 SID Slab Pruner adversarial proof suite.
    add_executable(test_w75_sid_wmma_0fn_cpu tests/test_w75_sid_wmma_0fn_cpu.cpp)
    target_include_directories(test_w75_sid_wmma_0fn_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_w75_sid_wmma_0fn_cpu COMMAND test_w75_sid_wmma_0fn_cpu)

    # CPU-only: Wave-76A Track 2 (F4B V4 bank_micro BF16 48-CTA tiled kernels + fused c2+r3 + Opus #23 IntactKV override).
    add_executable(test_w76_v4_bank_bf16_intactkv_cpu tests/test_w76_v4_bank_bf16_intactkv_cpu.cpp)
    target_include_directories(test_w76_v4_bank_bf16_intactkv_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_w76_v4_bank_bf16_intactkv_cpu COMMAND test_w76_v4_bank_bf16_intactkv_cpu)

    # CPU-only: Wave-76B Track 1 (Frontier 3 DeltaLog-GDP3 Stage A 0-ULP Base + V4 READ_ONLY_GHOST + VRAM/signature checks).
    add_executable(test_w76b_deltalog_gdp3_cpu tests/test_w76b_deltalog_gdp3_cpu.cpp)
    target_include_directories(test_w76b_deltalog_gdp3_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_w76b_deltalog_gdp3_cpu COMMAND test_w76b_deltalog_gdp3_cpu)

    # CPU-only: Wave-76B Track 2 (Prefill W2 IU8 w2_mode=215/2 parity + Born-Rule multi-slot LoRA L2 norm conservation).
    add_executable(test_w76b_pf_w2_iu8_born_cpu tests/test_w76b_pf_w2_iu8_born_cpu.cpp)
    target_include_directories(test_w76b_pf_w2_iu8_born_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_w76b_pf_w2_iu8_born_cpu COMMAND test_w76b_pf_w2_iu8_born_cpu)

    # CPU-only: Wave-77 Track 1 (Frontier 4C V4 3x2 rtr_ro macro pass + Modell Top-5 #1 MTP-4b RWF+Wiener logit fusion).
    add_executable(test_w77_v4_3x2_rtr_ro_rwf_cpu tests/test_w77_v4_3x2_rtr_ro_rwf_cpu.cpp)
    target_include_directories(test_w77_v4_3x2_rtr_ro_rwf_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_w77_v4_3x2_rtr_ro_rwf_cpu COMMAND test_w77_v4_3x2_rtr_ro_rwf_cpu)

    # CPU-only: Wave-82 P0 (--macro-rescue-fixes train/serve parity for verify_macro_r2: metadata keys
    # macro_no_combine_anchor / macro_decouple_reentry_gate / macro_fix_eta_clamp, Step-232 backward compat).
    add_executable(test_w82_v4_macro_rescue_cpu tests/test_w82_v4_macro_rescue_cpu.cpp)
    target_include_directories(test_w82_v4_macro_rescue_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    # Deterministic bit-exact equation parity: evaluate both transcriptions exactly as written (no FMA contraction).
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(test_w82_v4_macro_rescue_cpu PRIVATE -ffp-contract=off)
    endif()
    add_test(NAME test_w82_v4_macro_rescue_cpu COMMAND test_w82_v4_macro_rescue_cpu)

    # CPU-only: Wave-82 P0 (DICE coupled round RNG seed S_t, bit-exact hash/pos alignment,
    # DH16 min_p truncation + 1/Z_T peak prob fix, TVD=0 chi-squared, acceptance-jump MC).
    add_executable(test_w82_dice_seed_coupling_cpu tests/test_w82_dice_seed_coupling_cpu.cpp)
    target_include_directories(test_w82_dice_seed_coupling_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    if(NEFON_USE_HIP)
        target_include_directories(test_w82_dice_seed_coupling_cpu BEFORE PRIVATE ${NEFON_HIP_COMPAT_DIR})
        target_compile_definitions(test_w82_dice_seed_coupling_cpu PRIVATE NEFON_USE_HIP=1 __HIP_PLATFORM_AMD__=1)
        target_link_libraries(test_w82_dice_seed_coupling_cpu PRIVATE hip::host)
    endif()
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(test_w82_dice_seed_coupling_cpu PRIVATE -ffp-contract=off)
    endif()
    add_test(NAME test_w82_dice_seed_coupling_cpu COMMAND test_w82_dice_seed_coupling_cpu)
    # CPU-only: Wave-77 Track 2 (Frontier 1 Patch-E 2-Queue HSA AQL DAG + real AMDGPU COV5 ELF metadata & kernarg packer).
    add_executable(test_w77_aql_2queue_cov5_cpu
        tests/test_w77_aql_2queue_cov5_cpu.cpp
        csrc/nemochonk/nemochonk_aql_replay.cpp)
    target_include_directories(test_w77_aql_2queue_cov5_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_w77_aql_2queue_cov5_cpu COMMAND test_w77_aql_2queue_cov5_cpu)

    # CPU-only: Wave-77 Track 3 (Opus #19 Multiplicity KV shadow-log + INT8 LoRA-Tail M=4 bit-exactness).
    add_executable(test_w77_multiplicity_kv_lora_i8_cpu tests/test_w77_multiplicity_kv_lora_i8_cpu.cpp)
    target_include_directories(test_w77_multiplicity_kv_lora_i8_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_w77_multiplicity_kv_lora_i8_cpu COMMAND test_w77_multiplicity_kv_lora_i8_cpu)

    # CPU-only: Wave-77B Track 1 (AQL replay engine wiring policy extracted verbatim from nemochonk_engine.hpp).
    set(_w77b_aql_inc "${CMAKE_CURRENT_BINARY_DIR}/w77b_aql_wire_block.inc")
    add_custom_command(
        OUTPUT "${_w77b_aql_inc}"
        COMMAND python3 -c "import pathlib, sys; txt = pathlib.Path(sys.argv[1]).read_text(); a = txt.index(sys.argv[3]); b = txt.index(sys.argv[4]) + len(sys.argv[4]); pathlib.Path(sys.argv[2]).write_text(txt[a:b] + chr(10))"
                "${CMAKE_CURRENT_SOURCE_DIR}/include/nemochonk_engine.hpp" "${_w77b_aql_inc}"
                "// [W77B_AQL_WIRE_BEGIN]" "// [W77B_AQL_WIRE_END]"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/include/nemochonk_engine.hpp"
        COMMENT "Extracting [W77B_AQL_WIRE_BEGIN..END] from nemochonk_engine.hpp"
        VERBATIM)
    add_executable(test_w77b_engine_aql_wire_cpu
        tests/test_w77b_engine_aql_wire_cpu.cpp
        csrc/nemochonk/nemochonk_aql_replay.cpp
        "${_w77b_aql_inc}")
    target_include_directories(test_w77b_engine_aql_wire_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_BINARY_DIR})
    add_test(NAME test_w77b_engine_aql_wire_cpu COMMAND test_w77b_engine_aql_wire_cpu)

    # CPU-only: Wave-77B Track 2 (Live /api/config nowait_bias, NEFON_MULT_KV_SHADOW, CompactActiveSlabPlan 512K-2M).
    add_executable(test_w77b_live_nowait_multkv_cpu tests/test_w77b_live_nowait_multkv_cpu.cpp)
    target_link_libraries(test_w77b_live_nowait_multkv_cpu PRIVATE nefon_core Threads::Threads)
    add_test(NAME test_w77b_live_nowait_multkv_cpu COMMAND test_w77b_live_nowait_multkv_cpu
             WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/..")

    # CPU-only: Wave-78 Track 1 (64-CTA parallel merge, i4_fast b128, GpuSid64+AnchorDelta-Sub15, 256T NT gather).
    add_executable(test_w78_fast_idx_merge_gather_cpu tests/test_w78_fast_idx_merge_gather_cpu.cpp)
    target_include_directories(test_w78_fast_idx_merge_gather_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_w78_fast_idx_merge_gather_cpu COMMAND test_w78_fast_idx_merge_gather_cpu)

    # CPU-only: Wave-78 Track 2 (evict_planner 3-regime cost tables + effort=max tau=0).
    add_executable(test_w78_evict_regime_cpu tests/test_w78_evict_regime_cpu.cpp)
    target_include_directories(test_w78_evict_regime_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_w78_evict_regime_cpu COMMAND test_w78_evict_regime_cpu)

    # CPU-only: Wave-81 Astra 6.3 XHigh Audit — Server Persister & Thinking-Mode P0/P1 Fixes.
    add_executable(test_w81_astra_persister_cpu tests/test_w81_astra_persister_cpu.cpp)
    target_include_directories(test_w81_astra_persister_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    if(NEFON_USE_HIP)
        target_include_directories(test_w81_astra_persister_cpu BEFORE PRIVATE ${NEFON_HIP_COMPAT_DIR})
        target_compile_definitions(test_w81_astra_persister_cpu PRIVATE NEFON_USE_HIP=1 __HIP_PLATFORM_AMD__=1)
        target_link_libraries(test_w81_astra_persister_cpu PRIVATE hip::host Threads::Threads)
    else()
        target_link_libraries(test_w81_astra_persister_cpu PRIVATE Threads::Threads)
    endif()
    add_test(NAME test_w81_astra_persister_cpu COMMAND test_w81_astra_persister_cpu)

    # CPU-only: Wave-78 Track 3A (Hot-VRAM tier up to 2M + DIG-MTP v2 256-sink + 8-slot cyclic guard).
    set(_w78_t3a_inc "${CMAKE_CURRENT_BINARY_DIR}/w78_t3a_policy_block.inc")
    add_custom_command(
        OUTPUT "${_w78_t3a_inc}"
        COMMAND python3 -c "import pathlib, sys; txt = pathlib.Path(sys.argv[1]).read_text(); a = txt.index(sys.argv[3]); b = txt.index(sys.argv[4]) + len(sys.argv[4]); pathlib.Path(sys.argv[2]).write_text(txt[a:b] + chr(10))"
                "${CMAKE_CURRENT_SOURCE_DIR}/include/nemochonk_engine.hpp" "${_w78_t3a_inc}"
                "// [W78_T3A_POLICY_BEGIN]" "// [W78_T3A_POLICY_END]"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/include/nemochonk_engine.hpp"
        COMMENT "Extracting [W78_T3A_POLICY_BEGIN..END] from nemochonk_engine.hpp"
        VERBATIM)
    add_executable(test_w78_engine_vram_idx_digmtp_cpu
        tests/test_w78_engine_vram_idx_digmtp_cpu.cpp
        "${_w78_t3a_inc}")
    target_include_directories(test_w78_engine_vram_idx_digmtp_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_BINARY_DIR})
    add_test(NAME test_w78_engine_vram_idx_digmtp_cpu COMMAND test_w78_engine_vram_idx_digmtp_cpu)

    # CPU-only: Wave-78 Track 3B (Dual-Zone Idx, GpuSid64 slab carving, HugePage-Pin, Carbon P1-3 floor).
    set(_w78_t3b_inc "${CMAKE_CURRENT_BINARY_DIR}/w78_t3b_policy_block.inc")
    add_custom_command(
        OUTPUT "${_w78_t3b_inc}"
        COMMAND python3 -c "import pathlib, sys; txt = pathlib.Path(sys.argv[1]).read_text(); a = txt.index(sys.argv[3]); b = txt.index(sys.argv[4]) + len(sys.argv[4]); pathlib.Path(sys.argv[2]).write_text(txt[a:b] + chr(10))"
                "${CMAKE_CURRENT_SOURCE_DIR}/include/nemochonk_engine.hpp" "${_w78_t3b_inc}"
                "// [W78_T3B_POLICY_BEGIN]" "// [W78_T3B_POLICY_END]"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/include/nemochonk_engine.hpp"
        COMMENT "Extracting [W78_T3B_POLICY_BEGIN..END] from nemochonk_engine.hpp"
        VERBATIM)
    add_executable(test_w78_sid64_engine_wire_cpu
        tests/test_w78_sid64_engine_wire_cpu.cpp
        "${_w78_t3b_inc}")
    target_include_directories(test_w78_sid64_engine_wire_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_BINARY_DIR})
    target_link_libraries(test_w78_sid64_engine_wire_cpu PRIVATE Threads::Threads)
    add_test(NAME test_w78_sid64_engine_wire_cpu COMMAND test_w78_sid64_engine_wire_cpu)

    # CPU-only: Wave-79 standalone modules (Active Multiplicity-KV, mFlashKV-GPU CLOCK+EDEN, 2-MiB HugePage-Pin, OpticPak Vision, W79B SplitK/BF4B).
    add_executable(test_w79_multkv_active_cpu tests/test_w79_multkv_active_cpu.cpp)
    target_include_directories(test_w79_multkv_active_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_w79_multkv_active_cpu COMMAND test_w79_multkv_active_cpu)

    add_executable(test_w79_mflashkv_gpu_cpu tests/test_w79_mflashkv_gpu_cpu.cpp)
    target_include_directories(test_w79_mflashkv_gpu_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(test_w79_mflashkv_gpu_cpu PRIVATE Threads::Threads)
    add_test(NAME test_w79_mflashkv_gpu_cpu COMMAND test_w79_mflashkv_gpu_cpu)

    add_executable(test_w81_w80c_regression_fix_cpu tests/test_w81_w80c_regression_fix_cpu.cpp)
    target_include_directories(test_w81_w80c_regression_fix_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(test_w81_w80c_regression_fix_cpu PRIVATE Threads::Threads)
    add_test(NAME test_w81_w80c_regression_fix_cpu COMMAND test_w81_w80c_regression_fix_cpu ${CMAKE_CURRENT_SOURCE_DIR})

    add_executable(test_w83_sid64_mflashkv_fix_cpu tests/test_w83_sid64_mflashkv_fix_cpu.cpp)
    target_include_directories(test_w83_sid64_mflashkv_fix_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(test_w83_sid64_mflashkv_fix_cpu PRIVATE Threads::Threads)
    add_test(NAME test_w83_sid64_mflashkv_fix_cpu COMMAND test_w83_sid64_mflashkv_fix_cpu ${CMAKE_CURRENT_SOURCE_DIR})

    add_executable(test_w79_hugepage_pin_cpu tests/test_w79_hugepage_pin_cpu.cpp)
    target_include_directories(test_w79_hugepage_pin_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(test_w79_hugepage_pin_cpu PRIVATE Threads::Threads)
    add_test(NAME test_w79_hugepage_pin_cpu COMMAND test_w79_hugepage_pin_cpu)

    add_executable(test_w79_opticpak_cpu tests/test_w79_opticpak_cpu.cpp)
    target_include_directories(test_w79_opticpak_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w79_opticpak_cpu COMMAND test_w79_opticpak_cpu)

    add_executable(test_w81_opticpak_lru256_warmup_cpu tests/test_w81_opticpak_lru256_warmup_cpu.cpp)
    target_include_directories(test_w81_opticpak_lru256_warmup_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_link_libraries(test_w81_opticpak_lru256_warmup_cpu PRIVATE Threads::Threads)
    add_test(NAME test_w81_opticpak_lru256_warmup_cpu COMMAND test_w81_opticpak_lru256_warmup_cpu)

    add_executable(test_w79b_splitk_bf4b_cpu tests/test_w79b_splitk_bf4b_cpu.cpp)
    target_include_directories(test_w79b_splitk_bf4b_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_w79b_splitk_bf4b_cpu COMMAND test_w79b_splitk_bf4b_cpu)

    add_executable(test_w79b_lmhead_dh16_cpu tests/test_w79b_lmhead_dh16_cpu.cpp)
    target_include_directories(test_w79b_lmhead_dh16_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_w79b_lmhead_dh16_cpu COMMAND test_w79b_lmhead_dh16_cpu)

    add_executable(test_w85_longctx_prefill_box64_cpu tests/test_w85_longctx_prefill_box64_cpu.cpp)
    target_include_directories(test_w85_longctx_prefill_box64_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(test_w85_longctx_prefill_box64_cpu PRIVATE Threads::Threads)
    add_test(NAME test_w85_longctx_prefill_box64_cpu COMMAND test_w85_longctx_prefill_box64_cpu ${CMAKE_CURRENT_SOURCE_DIR})

    add_executable(test_w92_sid64_box64_decode_cpu tests/test_w92_sid64_box64_decode_cpu.cpp)
    target_include_directories(test_w92_sid64_box64_decode_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(test_w92_sid64_box64_decode_cpu PRIVATE Threads::Threads)
    add_test(NAME test_w92_sid64_box64_decode_cpu COMMAND test_w92_sid64_box64_decode_cpu ${CMAKE_CURRENT_SOURCE_DIR})

    # CPU-only: Wave-81 GDP-H3 48-CTA SplitHalfDV/FusedHalfDV48 & Router+MoE-Plan(+PreRot) parity (54.26M checks).
    add_executable(test_w81_gdp_router_fuse_cpu tests/test_w81_gdp_router_fuse_cpu.cpp)
    target_include_directories(test_w81_gdp_router_fuse_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_w81_gdp_router_fuse_cpu COMMAND test_w81_gdp_router_fuse_cpu)

    # CPU-only: native-linux pack / I token cache for unchanged chat messages.
    find_package(Threads REQUIRED)
    add_executable(test_segment_token_cache_cpu tests/test_segment_token_cache_cpu.cpp)
    target_include_directories(test_segment_token_cache_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(test_segment_token_cache_cpu PRIVATE Threads::Threads)
    add_test(NAME test_segment_token_cache_cpu COMMAND test_segment_token_cache_cpu)

    # CPU-only: native-linux pack / B KV mirror in the idle prefill scratch (layout and coherence protocol).
    add_executable(test_kv_scratch_mirror_cpu tests/test_kv_scratch_mirror_cpu.cpp)
    target_include_directories(test_kv_scratch_mirror_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_kv_scratch_mirror_cpu COMMAND test_kv_scratch_mirror_cpu)

    # CPU-only: native-linux pack / C one-kernel DSA row union against the sort-based reference.
    add_executable(test_dsa_union_bitmap_cpu tests/test_dsa_union_bitmap_cpu.cpp)
    target_include_directories(test_dsa_union_bitmap_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_dsa_union_bitmap_cpu COMMAND test_dsa_union_bitmap_cpu)

    # CPU-only: native-linux pack / E level schedule and fence rules of the AQL replay on a model of an AQL queue.
    add_executable(test_aql_replay_waves_cpu
        tests/test_aql_replay_waves_cpu.cpp
        csrc/nemochonk/nemochonk_aql_replay.cpp)
    target_include_directories(test_aql_replay_waves_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_aql_replay_waves_cpu COMMAND test_aql_replay_waves_cpu)

    # CPU-only: Wave-81 AQL-2 8-bank done_bank remap, ZeroSync bridge page, SharedReplayQueuePool & AdaptiveWait.
    add_executable(test_w81_aql2_zerosync_cpu
        tests/test_w81_aql2_zerosync_cpu.cpp
        csrc/nemochonk/nemochonk_aql_replay.cpp)
    target_include_directories(test_w81_aql2_zerosync_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(test_w81_aql2_zerosync_cpu PRIVATE Threads::Threads)
    add_test(NAME test_w81_aql2_zerosync_cpu COMMAND test_w81_aql2_zerosync_cpu)

    # CPU-only: Wave-85 AQL-2/AQL-3 silicon regression root-cause & beat-hipGraph verification suite.
    add_executable(test_w85_aql2_beat_hipgraph_cpu
        tests/test_w85_aql2_beat_hipgraph_cpu.cpp
        csrc/nemochonk/nemochonk_aql_replay.cpp)
    target_include_directories(test_w85_aql2_beat_hipgraph_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(test_w85_aql2_beat_hipgraph_cpu PRIVATE Threads::Threads)
    add_test(NAME test_w85_aql2_beat_hipgraph_cpu COMMAND test_w85_aql2_beat_hipgraph_cpu ${CMAKE_CURRENT_SOURCE_DIR})

    # CPU-only: Wave-92 T3 coarse 1-fork/1-join AQL-3 tail overlap (lm_head || MTP Step-0) & batched dig_mtp 2M->2.
    add_executable(test_w92_aql3_lmhead_mtp_overlap_cpu
        tests/test_w92_aql3_lmhead_mtp_overlap_cpu.cpp
        csrc/nemochonk/nemochonk_aql_replay.cpp)
    target_include_directories(test_w92_aql3_lmhead_mtp_overlap_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(test_w92_aql3_lmhead_mtp_overlap_cpu PRIVATE Threads::Threads)
    add_test(NAME test_w92_aql3_lmhead_mtp_overlap_cpu COMMAND test_w92_aql3_lmhead_mtp_overlap_cpu ${CMAKE_CURRENT_SOURCE_DIR})

    # CPU-only: Astra 6.3 W81 P0/P1 fixes (mFlashKV CTA-flush race, AQL-2 pool quiesce + 3-state, graph_any_order basename).
    add_executable(test_w81_astra_p0_mflash_aql_cpu
        tests/test_w81_astra_p0_mflash_aql_cpu.cpp
        csrc/nemochonk/nemochonk_aql_replay.cpp)
    target_include_directories(test_w81_astra_p0_mflash_aql_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(test_w81_astra_p0_mflash_aql_cpu PRIVATE Threads::Threads)
    add_test(NAME test_w81_astra_p0_mflash_aql_cpu COMMAND test_w81_astra_p0_mflash_aql_cpu ${CMAKE_CURRENT_SOURCE_DIR})

    # CPU-only: Wave-143-E (INV-24B) B=4 M=12 zero-hipGraphExec static HSA AQL-2 replay contract,
    # ring-8192/16384/32768 packet-budget validator, VRAM ledger, and COV5 catalog checks.
    add_executable(test_w143_e_b4_aql2_zero_exec_cpu
        tests/test_w143_e_b4_aql2_zero_exec_cpu.cpp
        csrc/nemochonk/nemochonk_aql_replay.cpp)
    target_include_directories(test_w143_e_b4_aql2_zero_exec_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(test_w143_e_b4_aql2_zero_exec_cpu PRIVATE Threads::Threads)
    add_test(NAME test_w143_e_b4_aql2_zero_exec_cpu COMMAND test_w143_e_b4_aql2_zero_exec_cpu ${CMAKE_CURRENT_SOURCE_DIR})

    # CPU-only: Wave-81 Astra §3.1/§3.2/§5.1/§5.2/§8.3/§9.1 prefix cache, V4 monotone halt gate & telemetry.
    add_executable(test_w81_astra_prefix_v4_cpu tests/test_w81_astra_prefix_v4_cpu.cpp)
    target_include_directories(test_w81_astra_prefix_v4_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    if(NEFON_USE_HIP)
        target_include_directories(test_w81_astra_prefix_v4_cpu BEFORE PRIVATE ${NEFON_HIP_COMPAT_DIR})
        target_compile_definitions(test_w81_astra_prefix_v4_cpu PRIVATE NEFON_USE_HIP=1 __HIP_PLATFORM_AMD__=1)
        target_link_libraries(test_w81_astra_prefix_v4_cpu PRIVATE hip::host Threads::Threads)
    else()
        target_link_libraries(test_w81_astra_prefix_v4_cpu PRIVATE Threads::Threads)
    endif()
    add_test(NAME test_w81_astra_prefix_v4_cpu COMMAND test_w81_astra_prefix_v4_cpu)

    # CPU-only: Wave-82 Track B2 continuous heterogeneous streaming batcher for Studio agents.
    add_executable(test_w82_b24_hetero_stream_cpu tests/test_w82_b24_hetero_stream_cpu.cpp)
    target_include_directories(test_w82_b24_hetero_stream_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    if(NEFON_USE_HIP)
        target_include_directories(test_w82_b24_hetero_stream_cpu BEFORE PRIVATE ${NEFON_HIP_COMPAT_DIR})
        target_compile_definitions(test_w82_b24_hetero_stream_cpu PRIVATE NEFON_USE_HIP=1 __HIP_PLATFORM_AMD__=1)
        target_link_libraries(test_w82_b24_hetero_stream_cpu PRIVATE hip::host Threads::Threads)
    else()
        target_link_libraries(test_w82_b24_hetero_stream_cpu PRIVATE Threads::Threads)
    endif()
    add_test(NAME test_w82_b24_hetero_stream_cpu COMMAND test_w82_b24_hetero_stream_cpu)

    # CPU-only: Wave-82 P1 #3 M=5..6 5-cliff elimination routing & Patch-J/L ProducerCaps parity.
    add_executable(test_w82_m56_cliffs_cpu tests/test_w82_m56_cliffs_cpu.cpp)
    target_include_directories(test_w82_m56_cliffs_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    if(NEFON_USE_HIP)
        target_include_directories(test_w82_m56_cliffs_cpu BEFORE PRIVATE ${NEFON_HIP_COMPAT_DIR})
        target_compile_definitions(test_w82_m56_cliffs_cpu PRIVATE NEFON_USE_HIP=1 __HIP_PLATFORM_AMD__=1)
        target_link_libraries(test_w82_m56_cliffs_cpu PRIVATE hip::host)
    endif()
    add_test(NAME test_w82_m56_cliffs_cpu COMMAND test_w82_m56_cliffs_cpu)

    # CPU-only: Wave-82 P07a In-Graph Step-0 MTP completion eligibility, latch, DICE/DSA-STR gating & parity.
    add_executable(test_w82_step0_mtp_cpu tests/test_w82_step0_mtp_cpu.cpp)
    target_include_directories(test_w82_step0_mtp_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    if(NEFON_USE_HIP)
        target_include_directories(test_w82_step0_mtp_cpu BEFORE PRIVATE ${NEFON_HIP_COMPAT_DIR})
        target_compile_definitions(test_w82_step0_mtp_cpu PRIVATE NEFON_USE_HIP=1 __HIP_PLATFORM_AMD__=1)
        target_link_libraries(test_w82_step0_mtp_cpu PRIVATE hip::host)
    endif()
    add_test(NAME test_w82_step0_mtp_cpu COMMAND test_w82_step0_mtp_cpu)

    # CPU-only: Wave-83 Track 2 (V4 ring/DeltaLog in-graph sampled DICE commit + static nowait_bias + V4 Step-0 unlock).
    add_executable(test_w83_v4_ingraph_dice_nowait_cpu tests/test_w83_v4_ingraph_dice_nowait_cpu.cpp)
    target_include_directories(test_w83_v4_ingraph_dice_nowait_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(test_w83_v4_ingraph_dice_nowait_cpu PRIVATE -ffp-contract=off)
    endif()
    add_test(NAME test_w83_v4_ingraph_dice_nowait_cpu COMMAND test_w83_v4_ingraph_dice_nowait_cpu)

    # CPU-only: Wave-82 P07b DSA-STR 1-warp NoPE-DSA pointer-copy OOV rescue, DIG-MTP bounds & TVD=0 parity.
    add_executable(test_w82_dsa_str_cpu tests/test_w82_dsa_str_cpu.cpp)
    target_include_directories(test_w82_dsa_str_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    if(NEFON_USE_HIP)
        target_include_directories(test_w82_dsa_str_cpu BEFORE PRIVATE ${NEFON_HIP_COMPAT_DIR})
        target_compile_definitions(test_w82_dsa_str_cpu PRIVATE NEFON_USE_HIP=1 __HIP_PLATFORM_AMD__=1)
        target_link_libraries(test_w82_dsa_str_cpu PRIVATE hip::host)
    endif()
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(test_w82_dsa_str_cpu PRIVATE -ffp-contract=off)
    endif()
    add_test(NAME test_w82_dsa_str_cpu COMMAND test_w82_dsa_str_cpu)

    # CPU-only: Wave-82 Track B3 Batch-MTP B=2,K=1 per-slot state/DIG/rollback isolation & exact VRAM deltas.
    add_executable(test_w82_batch_mtp_slots_cpu tests/test_w82_batch_mtp_slots_cpu.cpp)
    target_include_directories(test_w82_batch_mtp_slots_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_w82_batch_mtp_slots_cpu COMMAND test_w82_batch_mtp_slots_cpu)

    # CPU-only: Wave-110 Track C B=4 Batch-MTP spec-collapse root cause, sticky Hot-VRAM re-arm,
    # solo-bypass coalescer window, per-step resident-LoRA policy, and NEFON_* registry entries.
    add_executable(test_w110_b4_spec_collapse_cpu tests/test_w110_b4_spec_collapse_cpu.cpp)
    target_include_directories(test_w110_b4_spec_collapse_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    if(NEFON_USE_HIP)
        target_include_directories(test_w110_b4_spec_collapse_cpu BEFORE PRIVATE ${NEFON_HIP_COMPAT_DIR})
        target_compile_definitions(test_w110_b4_spec_collapse_cpu PRIVATE NEFON_USE_HIP=1 __HIP_PLATFORM_AMD__=1)
        target_link_libraries(test_w110_b4_spec_collapse_cpu PRIVATE hip::host)
    else()
        target_link_libraries(test_w110_b4_spec_collapse_cpu PRIVATE CUDA::cudart)
    endif()
    add_test(NAME test_w110_b4_spec_collapse_cpu COMMAND test_w110_b4_spec_collapse_cpu)

    # CPU-only: Wave-111 Track A B=4 54.2ms -> <20ms Turbo Suite (M<=16 Split-K, graph narrowing,
    # per-row in-graph nowait_bias, parallel GDP-H3 + V4 READ_ONLY_GHOST parity oracle, DIG MQA
    # parallel dispatch, idle ""->slot3a cohort admission, B=4 SpecDepth, LM-Head BM=12 argmax).
    add_executable(test_w111_a_b4_400_turbo_cpu tests/test_w111_a_b4_400_turbo_cpu.cpp)
    target_include_directories(test_w111_a_b4_400_turbo_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    if(NEFON_USE_HIP)
        target_include_directories(test_w111_a_b4_400_turbo_cpu BEFORE PRIVATE ${NEFON_HIP_COMPAT_DIR})
        target_compile_definitions(test_w111_a_b4_400_turbo_cpu PRIVATE NEFON_USE_HIP=1 __HIP_PLATFORM_AMD__=1)
        target_link_libraries(test_w111_a_b4_400_turbo_cpu PRIVATE hip::host pthread)
    else()
        target_link_libraries(test_w111_a_b4_400_turbo_cpu PRIVATE CUDA::cudart pthread)
    endif()
    add_test(NAME test_w111_a_b4_400_turbo_cpu COMMAND test_w111_a_b4_400_turbo_cpu)

    # CPU-only: Wave-136-A GDP-32L batch-parallel occupancy / spectral-anchor / compact-ghost audit+patch.
    add_executable(test_w136_a_gdp_parallel_turbo_cpu tests/test_w136_a_gdp_parallel_turbo_cpu.cpp)
    target_include_directories(test_w136_a_gdp_parallel_turbo_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    if(NEFON_USE_HIP)
        target_include_directories(test_w136_a_gdp_parallel_turbo_cpu BEFORE PRIVATE ${NEFON_HIP_COMPAT_DIR})
        target_compile_definitions(test_w136_a_gdp_parallel_turbo_cpu PRIVATE NEFON_USE_HIP=1 __HIP_PLATFORM_AMD__=1)
        target_link_libraries(test_w136_a_gdp_parallel_turbo_cpu PRIVATE hip::host pthread)
    else()
        target_link_libraries(test_w136_a_gdp_parallel_turbo_cpu PRIVATE CUDA::cudart pthread)
    endif()
    add_test(NAME test_w136_a_gdp_parallel_turbo_cpu COMMAND test_w136_a_gdp_parallel_turbo_cpu)

    # CPU-only: Wave-112 Track A B=4 450+ agg tok/s, idle LoRA transitions, 100K HOT decode fix,
    # and >131K spill Hot-VRAM auto-rearm (0 HTTP 500s).
    add_executable(test_w112_a_b4_450_and_100k_cpu tests/test_w112_a_b4_450_and_100k_cpu.cpp)
    target_include_directories(test_w112_a_b4_450_and_100k_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    if(NEFON_USE_HIP)
        target_include_directories(test_w112_a_b4_450_and_100k_cpu BEFORE PRIVATE ${NEFON_HIP_COMPAT_DIR})
        target_compile_definitions(test_w112_a_b4_450_and_100k_cpu PRIVATE NEFON_USE_HIP=1 __HIP_PLATFORM_AMD__=1)
        target_link_libraries(test_w112_a_b4_450_and_100k_cpu PRIVATE hip::host pthread)
    else()
        target_link_libraries(test_w112_a_b4_450_and_100k_cpu PRIVATE CUDA::cudart pthread)
    endif()
    add_test(NAME test_w112_a_b4_450_and_100k_cpu COMMAND test_w112_a_b4_450_and_100k_cpu)
    # CPU-only: Wave-82 Track B1 W49A 8M + Hot-VRAM + B=2..4 non-slab multi-slot engine route & VRAM reserve.
    add_executable(test_w82_b24_w49a_engine_cpu tests/test_w82_b24_w49a_engine_cpu.cpp)
    target_include_directories(test_w82_b24_w49a_engine_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    if(NEFON_USE_HIP)
        target_include_directories(test_w82_b24_w49a_engine_cpu BEFORE PRIVATE ${NEFON_HIP_COMPAT_DIR})
        target_compile_definitions(test_w82_b24_w49a_engine_cpu PRIVATE NEFON_USE_HIP=1 __HIP_PLATFORM_AMD__=1)
        target_link_libraries(test_w82_b24_w49a_engine_cpu PRIVATE hip::host)
    endif()
    add_test(NAME test_w82_b24_w49a_engine_cpu COMMAND test_w82_b24_w49a_engine_cpu)

    # CPU-only: Wave-83 Track 9 P0 hotfixes (FMA contraction, MTP topk shortcut renorm, mtp_dense_nt_override, rid=44 spill, 32/48 MiB slack, NEFON_VERIFY_K_MAX).
    add_executable(test_w83_p0_hotfixes_cpu tests/test_w83_p0_hotfixes_cpu.cpp)
    target_include_directories(test_w83_p0_hotfixes_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    if(NEFON_USE_HIP)
        target_include_directories(test_w83_p0_hotfixes_cpu BEFORE PRIVATE ${NEFON_HIP_COMPAT_DIR})
        target_compile_definitions(test_w83_p0_hotfixes_cpu PRIVATE NEFON_USE_HIP=1 __HIP_PLATFORM_AMD__=1)
        target_link_libraries(test_w83_p0_hotfixes_cpu PRIVATE hip::host)
    endif()
    add_test(NAME test_w83_p0_hotfixes_cpu COMMAND test_w83_p0_hotfixes_cpu)
    set_tests_properties(test_w83_p0_hotfixes_cpu PROPERTIES ENVIRONMENT "W83_SRC_ROOT=${CMAKE_CURRENT_SOURCE_DIR}/..")

    # CPU-only: Wave-83 Track 1 B=2..4 continuous Studio streaming batching per-row decensor + V4 hygiene + 196608 rung.
    add_executable(test_w83_b4_decensor_batch_cpu tests/test_w83_b4_decensor_batch_cpu.cpp)
    target_include_directories(test_w83_b4_decensor_batch_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    if(NEFON_USE_HIP)
        target_include_directories(test_w83_b4_decensor_batch_cpu BEFORE PRIVATE ${NEFON_HIP_COMPAT_DIR})
        target_compile_definitions(test_w83_b4_decensor_batch_cpu PRIVATE NEFON_USE_HIP=1 __HIP_PLATFORM_AMD__=1)
        target_link_libraries(test_w83_b4_decensor_batch_cpu PRIVATE hip::host Threads::Threads)
    else()
        target_link_libraries(test_w83_b4_decensor_batch_cpu PRIVATE Threads::Threads)
    endif()
    add_test(NAME test_w83_b4_decensor_batch_cpu COMMAND test_w83_b4_decensor_batch_cpu)

    # CPU-only: Wave-83 Track 4 standalone NEFON_GRAPH_TAIL_DECENSOR (DYN_OUT=true + strided batch) & NEFON_EXL3_MOE_W2_2N_PIPE.
    add_executable(test_w83_w2_pipe_and_decensor_tail_cpu tests/test_w83_w2_pipe_and_decensor_tail_cpu.cpp)
    target_include_directories(test_w83_w2_pipe_and_decensor_tail_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_options(test_w83_w2_pipe_and_decensor_tail_cpu PRIVATE -Wno-unknown-pragmas)
    add_test(NAME test_w83_w2_pipe_and_decensor_tail_cpu COMMAND test_w83_w2_pipe_and_decensor_tail_cpu)

    # CPU-only: Wave-83 Track 5 NEFON_GRAPH_MTP_KNOWN + NEFON_MTP_GRAPH_OPT barrier reduction & MtpNormTail parity.
    add_executable(test_w83_mtp_graph_fusion_cpu tests/test_w83_mtp_graph_fusion_cpu.cpp)
    target_include_directories(test_w83_mtp_graph_fusion_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_w83_mtp_graph_fusion_cpu COMMAND test_w83_mtp_graph_fusion_cpu)

    # CPU-only: Wave-83 Track 6 OpticPak SHA-NI + AVX2 bicubic + 3x16 MiB ring + NoPE-FAS-KV 4 KiB u_l hook.
    add_executable(test_w83_opticpak_nopefas_cpu tests/test_w83_opticpak_nopefas_cpu.cpp)
    target_include_directories(test_w83_opticpak_nopefas_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_link_libraries(test_w83_opticpak_nopefas_cpu PRIVATE Threads::Threads)
    add_test(NAME test_w83_opticpak_nopefas_cpu COMMAND test_w83_opticpak_nopefas_cpu)

    # CPU-only: Wave-84 Track A V4 3x1 M=4..6 single-launch BF16 fused micro-loop + barrier replay.
    add_executable(test_w84_v4_m4_sub11ms_cpu tests/test_w84_v4_m4_sub11ms_cpu.cpp)
    target_include_directories(test_w84_v4_m4_sub11ms_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_w84_v4_m4_sub11ms_cpu COMMAND test_w84_v4_m4_sub11ms_cpu)

    # CPU-only: Wave-84 Track B S_{t+1} pre-staged Step-0 DICE seed (TVD=0) + NEFON_EVICT_UTILITY_V2 M=2-trap fix.
    add_executable(test_w84_step0_dice_evict_cpu tests/test_w84_step0_dice_evict_cpu.cpp)
    target_include_directories(test_w84_step0_dice_evict_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    if(NEFON_USE_HIP)
        target_include_directories(test_w84_step0_dice_evict_cpu BEFORE PRIVATE ${NEFON_HIP_COMPAT_DIR})
        target_compile_definitions(test_w84_step0_dice_evict_cpu PRIVATE NEFON_USE_HIP=1 __HIP_PLATFORM_AMD__=1)
        target_link_libraries(test_w84_step0_dice_evict_cpu PRIVATE hip::host)
    endif()
    add_test(NAME test_w84_step0_dice_evict_cpu COMMAND test_w84_step0_dice_evict_cpu)

    # CPU-only: Wave-84 Track C NoPE-FAS-KV GPU Priority-CLOCK + B=2..4 slot-0 DeltaLog-GDP3 + W49A reserve.
    add_executable(test_w84_nopefas_gpu_and_b4_deltalog_cpu tests/test_w84_nopefas_gpu_and_b4_deltalog_cpu.cpp)
    target_include_directories(test_w84_nopefas_gpu_and_b4_deltalog_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    if(NEFON_USE_HIP)
        target_include_directories(test_w84_nopefas_gpu_and_b4_deltalog_cpu BEFORE PRIVATE ${NEFON_HIP_COMPAT_DIR})
        target_compile_definitions(test_w84_nopefas_gpu_and_b4_deltalog_cpu PRIVATE NEFON_USE_HIP=1 __HIP_PLATFORM_AMD__=1)
        target_link_libraries(test_w84_nopefas_gpu_and_b4_deltalog_cpu PRIVATE hip::host Threads::Threads)
    else()
        target_link_libraries(test_w84_nopefas_gpu_and_b4_deltalog_cpu PRIVATE Threads::Threads)
    endif()
    add_test(NAME test_w84_nopefas_gpu_and_b4_deltalog_cpu COMMAND test_w84_nopefas_gpu_and_b4_deltalog_cpu)

    # CPU-only: Wave-84 Track D Hybrid 2-branch DH16/SAM speculative tree verification (TVD=0).
    add_executable(test_w84_dh16_2branch_tree_cpu tests/test_w84_dh16_2branch_tree_cpu.cpp)
    target_include_directories(test_w84_dh16_2branch_tree_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_w84_dh16_2branch_tree_cpu COMMAND test_w84_dh16_2branch_tree_cpu)

    # CPU-only: Wave-84 Track E Non-Hot MoE W1 Direct-IU8 BM128/BM64 + 4-band LPT ordering.
    add_executable(test_w84_prefill_nonhot_moe_cpu tests/test_w84_prefill_nonhot_moe_cpu.cpp)
    target_include_directories(test_w84_prefill_nonhot_moe_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_w84_prefill_nonhot_moe_cpu COMMAND test_w84_prefill_nonhot_moe_cpu)

    # CPU-only: Wave-85 Track 2 V4 3x2 rtr_ro Full P0-B Day-1 parity (208/208 tensors).
    add_executable(test_w85_v4_p0b_full_parity_cpu tests/test_w85_v4_p0b_full_parity_cpu.cpp)
    target_include_directories(test_w85_v4_p0b_full_parity_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_w85_v4_p0b_full_parity_cpu COMMAND test_w85_v4_p0b_full_parity_cpu)

    # CPU-only: Wave-85 Track 3 EAGLE-3 WideRes-Tap MTP-v5 contract & parity.
    add_executable(test_w85_eagle3_wideres_tap_cpu tests/test_w85_eagle3_wideres_tap_cpu.cpp)
    target_include_directories(test_w85_eagle3_wideres_tap_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_w85_eagle3_wideres_tap_cpu COMMAND test_w85_eagle3_wideres_tap_cpu)
    set_tests_properties(test_w85_eagle3_wideres_tap_cpu PROPERTIES ENVIRONMENT "W85_SRC_ROOT=${CMAKE_CURRENT_SOURCE_DIR}/..")

    # CPU-only: Wave-86 Track 1 EXL3 multi split-K gfx1100 ISA opt parity & contract.
    add_executable(test_w86_exl3_multi_cpu tests/test_w86_exl3_multi_cpu.cpp)
    target_include_directories(test_w86_exl3_multi_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_w86_exl3_multi_cpu COMMAND test_w86_exl3_multi_cpu)

    # CPU-only: Wave-86 Track 2 LM-head 654 dot2 W86 opt + W363 FP8 GEMV ISA opt parity.
    add_executable(test_w86_lmhead_bnb_w363_cpu tests/test_w86_lmhead_bnb_w363_cpu.cpp)
    target_include_directories(test_w86_lmhead_bnb_w363_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_w86_lmhead_bnb_w363_cpu COMMAND test_w86_lmhead_bnb_w363_cpu)

    # CPU-only: Wave-86 Track 3 B=4 Studio Turbo continuous batching & W49A route parity.
    add_executable(test_w86_b4_batch_turbo_cpu tests/test_w86_b4_batch_turbo_cpu.cpp)
    target_include_directories(test_w86_b4_batch_turbo_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    if(NEFON_USE_HIP)
        target_include_directories(test_w86_b4_batch_turbo_cpu BEFORE PRIVATE ${NEFON_HIP_COMPAT_DIR})
        target_compile_definitions(test_w86_b4_batch_turbo_cpu PRIVATE NEFON_USE_HIP=1 __HIP_PLATFORM_AMD__=1)
        target_link_libraries(test_w86_b4_batch_turbo_cpu PRIVATE hip::host Threads::Threads)
    else()
        target_link_libraries(test_w86_b4_batch_turbo_cpu PRIVATE Threads::Threads)
    endif()
    add_test(NAME test_w86_b4_batch_turbo_cpu COMMAND test_w86_b4_batch_turbo_cpu)

    # CPU-only: Wave-86 Track 4 Agentic multi-turn warm-prefix TTFT turbo & HotTailSnapshotRing.
    add_executable(test_w86_agentic_ttft_prefix_cpu tests/test_w86_agentic_ttft_prefix_cpu.cpp)
    target_include_directories(test_w86_agentic_ttft_prefix_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_link_libraries(test_w86_agentic_ttft_prefix_cpu PRIVATE Threads::Threads)
    add_test(NAME test_w86_agentic_ttft_prefix_cpu COMMAND test_w86_agentic_ttft_prefix_cpu)

    # CPU-only: Wave-87 Track 1 WSS-MoE Wiener-Sphere shrinkage & batch-aware singleton pruning.
    add_executable(test_w87_wss_moe_cpu tests/test_w87_wss_moe_cpu.cpp)
    target_include_directories(test_w87_wss_moe_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w87_wss_moe_cpu COMMAND test_w87_wss_moe_cpu)

    # CPU-only: Wave-87 Track 2 V4 Zero-LMHead cert skip + halt-tap parity + Born-Rule user-scale norm.
    add_executable(test_w87_v4_zero_lmhead_halt_born_cpu tests/test_w87_v4_zero_lmhead_halt_born_cpu.cpp)
    target_include_directories(test_w87_v4_zero_lmhead_halt_born_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w87_v4_zero_lmhead_halt_born_cpu COMMAND test_w87_v4_zero_lmhead_halt_born_cpu)

    # CPU-only: Wave-87 Track 3 Lantern-HOLA-FAS mFlashKV surprise pin & 3-bit FAS Priority-CLOCK.
    add_executable(test_w87_lantern_hola_fas_cpu tests/test_w87_lantern_hola_fas_cpu.cpp)
    target_include_directories(test_w87_lantern_hola_fas_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w87_lantern_hola_fas_cpu COMMAND test_w87_lantern_hola_fas_cpu)

    # CPU-only: Wave-88 Track 1 MTP-DiagSplit additive corrector & LM-Head Tiered 854.
    add_executable(test_w88_mtp_diagsplit_lmhead854_cpu tests/test_w88_mtp_diagsplit_lmhead854_cpu.cpp)
    target_include_directories(test_w88_mtp_diagsplit_lmhead854_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w88_mtp_diagsplit_lmhead854_cpu COMMAND test_w88_mtp_diagsplit_lmhead854_cpu)

    # CPU-only: Wave-90 Track 2 V4 pair-local 96 MiB MALL cache-reuse policy & weight byte census.
    add_executable(test_w90_v4_pair_mall_reuse_cpu tests/test_w90_v4_pair_mall_reuse_cpu.cpp)
    target_include_directories(test_w90_v4_pair_mall_reuse_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    if(NEFON_USE_HIP)
        target_include_directories(test_w90_v4_pair_mall_reuse_cpu BEFORE PRIVATE ${NEFON_HIP_COMPAT_DIR})
        target_compile_definitions(test_w90_v4_pair_mall_reuse_cpu PRIVATE NEFON_USE_HIP=1 __HIP_PLATFORM_AMD__=1)
        target_link_libraries(test_w90_v4_pair_mall_reuse_cpu PRIVATE hip::host)
    endif()
    add_test(NAME test_w90_v4_pair_mall_reuse_cpu COMMAND test_w90_v4_pair_mall_reuse_cpu)

    # CPU-only: Wave-91 T2 V4 3x2 rtr_ro bugfixes & opt-in zero-KL-drift speedup suite.
    add_executable(test_w91_v4_3x2_r2_opt_cpu tests/test_w91_v4_3x2_r2_opt_cpu.cpp)
    target_include_directories(test_w91_v4_3x2_r2_opt_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    if(NEFON_USE_HIP)
        target_include_directories(test_w91_v4_3x2_r2_opt_cpu BEFORE PRIVATE ${NEFON_HIP_COMPAT_DIR})
        target_compile_definitions(test_w91_v4_3x2_r2_opt_cpu PRIVATE NEFON_USE_HIP=1 __HIP_PLATFORM_AMD__=1)
        target_link_libraries(test_w91_v4_3x2_r2_opt_cpu PRIVATE hip::host)
    endif()
    add_test(NAME test_w91_v4_3x2_r2_opt_cpu COMMAND test_w91_v4_3x2_r2_opt_cpu)

    add_executable(test_w104_effort_macro_cpu tests/test_w104_effort_macro_cpu.cpp)
    target_include_directories(test_w104_effort_macro_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME test_w104_effort_macro_cpu COMMAND test_w104_effort_macro_cpu)

    # CPU-only: Wave-88 Track 2 GDP-Spectral-Anchor breaker-gated loop-killer.
    add_executable(test_w88_gdp_spectral_anchor_cpu tests/test_w88_gdp_spectral_anchor_cpu.cpp)
    target_include_directories(test_w88_gdp_spectral_anchor_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w88_gdp_spectral_anchor_cpu COMMAND test_w88_gdp_spectral_anchor_cpu)

    # CPU-only: Wave-92 Part A Entropy-Coupled-SpecDepth policy & state-machine suite.
    add_executable(test_w92_specdepth_policy_cpu tests/test_w92_specdepth_policy_cpu.cpp)
    target_include_directories(test_w92_specdepth_policy_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w92_specdepth_policy_cpu COMMAND test_w92_specdepth_policy_cpu ${CMAKE_CURRENT_SOURCE_DIR})

    # CPU-only: Wave-92 Part B Surprise-Escalated-KV policy, HBM2 proof & RM quantile suite.
    add_executable(test_w92_surprise_kv_policy_cpu tests/test_w92_surprise_kv_policy_cpu.cpp)
    target_include_directories(test_w92_surprise_kv_policy_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w92_surprise_kv_policy_cpu COMMAND test_w92_surprise_kv_policy_cpu)

    # CPU-only: Wave-95 e8fda8a Surprise-KV bit-11, Dual-Knob AB, WY I$ & LoRA C=4 numeric golden suite.
    add_executable(test_w95_e8fda8a_dualknob_lora_golden_cpu tests/test_w95_e8fda8a_dualknob_lora_golden_cpu.cpp)
    target_include_directories(test_w95_e8fda8a_dualknob_lora_golden_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_options(test_w95_e8fda8a_dualknob_lora_golden_cpu PRIVATE
        -Wno-unknown-pragmas -fno-strict-aliasing -ffp-contract=off)
    add_test(NAME test_w95_e8fda8a_dualknob_lora_golden_cpu
             COMMAND test_w95_e8fda8a_dualknob_lora_golden_cpu ${CMAKE_CURRENT_SOURCE_DIR})

    # CPU-only: Wave-96 Zoom-Out P0 slab decoupling, dual-CCD topology, MALL-coloring,
    # exact DH20K entropy, cost-coupled Bellman spec_chain, & Macro-R2 TopK reuse suite.
    add_executable(test_w96_p0_mall_topology_specdepth_cpu
        tests/test_w96_p0_mall_topology_specdepth_cpu.cpp
        "${_w78_t3b_inc}")
    target_include_directories(test_w96_p0_mall_topology_specdepth_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party
        ${CMAKE_CURRENT_BINARY_DIR})
    target_link_libraries(test_w96_p0_mall_topology_specdepth_cpu PRIVATE Threads::Threads)
    add_test(NAME test_w96_p0_mall_topology_specdepth_cpu COMMAND test_w96_p0_mall_topology_specdepth_cpu)

    # Extract the production policy without pulling HIP headers into the CPU test.
    set(_w113c_inc "${CMAKE_CURRENT_BINARY_DIR}/w113_c_policy.inc")
    add_custom_command(OUTPUT "${_w113c_inc}"
        COMMAND python3 -c "import pathlib, sys; txt = pathlib.Path(sys.argv[1]).read_text(); pathlib.Path(sys.argv[2]).write_text(txt.split('// [W113_C_POLICY_BEGIN]')[1].split('// [W113_C_POLICY_END]')[0])"
            "${CMAKE_CURRENT_SOURCE_DIR}/include/nemochonk_engine.hpp" "${_w113c_inc}"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/include/nemochonk_engine.hpp" VERBATIM)
    add_executable(test_w113_c_prefix_cache_and_100k_cpu
        tests/test_w113_c_prefix_cache_and_100k_cpu.cpp csrc/runtime/prefix_disk_spill.cpp "${_w113c_inc}")
    target_include_directories(test_w113_c_prefix_cache_and_100k_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/third_party ${CMAKE_CURRENT_BINARY_DIR})
    target_link_libraries(test_w113_c_prefix_cache_and_100k_cpu PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
    add_test(NAME test_w113_c_prefix_cache_and_100k_cpu COMMAND test_w113_c_prefix_cache_and_100k_cpu)

    # CPU-only: Wave-114-B FastLoop (arXiv:2612.43564) Mixed-Depth M=8 wavefront host-side control plane.
    # Pure C++20 (no HIP): strict <= 31.162 MiB WY-Shadow proof, 2-slot commit/rollback over all 9/9 cutoffs
    # (digest state machine + 0-ULP float parity), TVD=0 Gumbel-Max parity vs the W112-Pi1 contract fixture,
    # exhaustive eligibility/fallback matrix, controller shadow tracking. ASan+UBSan.
    add_executable(test_w114_b_fastloop_m8_cpu tests/test_w114_b_fastloop_m8_cpu.cpp)
    target_include_directories(test_w114_b_fastloop_m8_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures)
    target_compile_features(test_w114_b_fastloop_m8_cpu PRIVATE cxx_std_20)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(test_w114_b_fastloop_m8_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic
            -fsanitize=address,undefined -fno-omit-frame-pointer -O1 -g)
        target_link_options(test_w114_b_fastloop_m8_cpu PRIVATE -fsanitize=address,undefined)
    endif()
    add_test(NAME test_w114_b_fastloop_m8_cpu COMMAND test_w114_b_fastloop_m8_cpu)

    # CPU-only: Wave-115 Opus-2 FastLoop M=8 active-batch observer + B=4 SpecDepth persistent gate/telemetry.
    add_executable(test_w115_opus2_fastloop_b4sd_cpu tests/test_w115_opus2_fastloop_b4sd_cpu.cpp)
    target_include_directories(test_w115_opus2_fastloop_b4sd_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures)
    target_compile_features(test_w115_opus2_fastloop_b4sd_cpu PRIVATE cxx_std_20)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(test_w115_opus2_fastloop_b4sd_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic
            -fsanitize=address,undefined -fno-omit-frame-pointer -O1 -g)
        target_link_options(test_w115_opus2_fastloop_b4sd_cpu PRIVATE -fsanitize=address,undefined)
    endif()
    add_test(NAME test_w115_opus2_fastloop_b4sd_cpu COMMAND test_w115_opus2_fastloop_b4sd_cpu)

    add_executable(test_w115b_c_xtx_ddr5_131k_cpu tests/test_w115b_c_xtx_ddr5_131k_cpu.cpp)
    target_include_directories(test_w115b_c_xtx_ddr5_131k_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(test_w115b_c_xtx_ddr5_131k_cpu PRIVATE cxx_std_20)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(test_w115b_c_xtx_ddr5_131k_cpu PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
        target_link_options(test_w115b_c_xtx_ddr5_131k_cpu PRIVATE -fsanitize=address,undefined)
    endif()
    add_test(NAME test_w115b_c_xtx_ddr5_131k_cpu COMMAND test_w115b_c_xtx_ddr5_131k_cpu)
    # CPU-only: Wave-116 Track A FastLoop (arXiv:2612.43564) Mixed-Depth M=8 wavefront FUSED data-plane
    # control core (NEFON_V4_FASTLOOP_M8_FUSED). Pure C++20 (no HIP): per-row kernel-mode contract,
    # hazard-free row-split graph choreography (constexpr liveness simulation), 0-ULP commit/rollback over
    # all 9/9 cutoffs a=0..8 vs the contract fixture AND the 2-slot WY-Shadow host reference, planner parity,
    # TVD=0 Gumbel-Max coupling, default-OFF / fail-closed invariants, exact <= 31.162 MiB VRAM budget. ASan+UBSan.
    add_executable(test_w116_a_fastloop_m8_fused_cpu tests/test_w116_a_fastloop_m8_fused_cpu.cpp)
    target_include_directories(test_w116_a_fastloop_m8_fused_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures)
    target_compile_features(test_w116_a_fastloop_m8_fused_cpu PRIVATE cxx_std_20)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(test_w116_a_fastloop_m8_fused_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic
            -fsanitize=address,undefined -fno-omit-frame-pointer -O1 -g)
        target_link_options(test_w116_a_fastloop_m8_fused_cpu PRIVATE -fsanitize=address,undefined)
    endif()
    add_test(NAME test_w116_a_fastloop_m8_fused_cpu COMMAND test_w116_a_fastloop_m8_fused_cpu)

    # CPU-only (0% GPU): Wave-116 Track B 5L Late-Mount Repo-KV Slab (L30..L64, qo=3..7) host/IPC/HTTP
    # control-plane: kShmAbiVer=1 opcode 0..18 ABI asserts + zero-ABI-break Op 18 wire proof, 5L mask,
    # unstripped-BOS hard reject (KILL-1), BC/BD Age-0 tombstone manager (120-edit-day simulation,
    # 0 overflows), Online-LSE side-band parity (<= 1e-6), HBM2 budget reconciliation @500K & @2M,
    # B=4 zero-copy shared-slab refcounting (KILL-3) and the HTTP bridge. ASan+UBSan.
    add_executable(test_w116_b_repo_kv_slab_5l_cpu tests/test_w116_b_repo_kv_slab_5l_cpu.cpp)
    target_include_directories(test_w116_b_repo_kv_slab_5l_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/pro7_sidecar)
    target_compile_features(test_w116_b_repo_kv_slab_5l_cpu PRIVATE cxx_std_20)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(test_w116_b_repo_kv_slab_5l_cpu PRIVATE -Wall -Wextra -Werror
            -fsanitize=address,undefined -fno-omit-frame-pointer -O1 -g)
        target_link_options(test_w116_b_repo_kv_slab_5l_cpu PRIVATE -fsanitize=address,undefined)
    endif()
    add_test(NAME test_w116_b_repo_kv_slab_5l_cpu COMMAND test_w116_b_repo_kv_slab_5l_cpu)

    # CPU-only (0% GPU): Wave-117 Track B FastLoop M=8 fused data plane — the three per-row mechanisms
    # materialized (dsa_write_mask via the store kernels' d_write_pos[m] < 0 sentinel, gdp_ghost_rows via the
    # row-split dispatch, k_micro_per_row via speed_row_mask), emitter_wired = 1 (emit plan built + validated),
    # isolated M=8 graph key, CPU bit-exact parity of dsa_write_mask / gdp_ghost_rows across all 9 cutoffs
    # a = 0..8 (with negative controls), fastloop_m8_fused_v2 JSON telemetry, default-OFF zero-change. ASan+UBSan.
    add_executable(test_w117_b_fastloop_m8_emitter_cpu tests/test_w117_b_fastloop_m8_emitter_cpu.cpp)
    target_include_directories(test_w117_b_fastloop_m8_emitter_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w117_b_fastloop_m8_emitter_cpu PRIVATE cxx_std_20)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(test_w117_b_fastloop_m8_emitter_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic
            -Wshadow -fsanitize=address,undefined -fno-omit-frame-pointer -O1 -g)
        target_link_options(test_w117_b_fastloop_m8_emitter_cpu PRIVATE -fsanitize=address,undefined)
    endif()
    add_test(NAME test_w117_b_fastloop_m8_emitter_cpu COMMAND test_w117_b_fastloop_m8_emitter_cpu)

    add_executable(test_w119b_b_fastloop_m8_exec_cpu tests/test_w119b_b_fastloop_m8_exec_cpu.cpp)
    target_include_directories(test_w119b_b_fastloop_m8_exec_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w119b_b_fastloop_m8_exec_cpu PRIVATE cxx_std_20)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(test_w119b_b_fastloop_m8_exec_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic
            -Wshadow -fsanitize=address,undefined -fno-omit-frame-pointer -O1 -g)
        target_link_options(test_w119b_b_fastloop_m8_exec_cpu PRIVATE -fsanitize=address,undefined)
    endif()
    add_test(NAME test_w119b_b_fastloop_m8_exec_cpu COMMAND test_w119b_b_fastloop_m8_exec_cpu)
    # Wave-120 Track A: LastKV device plan, kernel mirror, fail-closed gate and /health schema.
    add_executable(test_w120_a_lastkv_device_cpu tests/test_w120_a_lastkv_device_cpu.cpp)
    target_include_directories(test_w120_a_lastkv_device_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w120_a_lastkv_device_cpu PRIVATE cxx_std_20)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(test_w120_a_lastkv_device_cpu PRIVATE -UNDEBUG -Wall -Wextra -Werror -Wpedantic
            -Wshadow -fsanitize=address,undefined -fno-omit-frame-pointer -O1 -g)
        target_link_options(test_w120_a_lastkv_device_cpu PRIVATE -fsanitize=address,undefined)
    endif()
    add_test(NAME test_w120_a_lastkv_device_cpu COMMAND test_w120_a_lastkv_device_cpu)
    # Wave-121 Track C: LastKV v2 loader, M_idx mirror, causal split, online-LSE merge and /health schema.
    add_executable(test_w121_c_lastkv_v2_cpu tests/test_w121_c_lastkv_v2_cpu.cpp)
    target_include_directories(test_w121_c_lastkv_v2_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w121_c_lastkv_v2_cpu PRIVATE cxx_std_20)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(test_w121_c_lastkv_v2_cpu PRIVATE -UNDEBUG -Wall -Wextra -Werror -Wpedantic
            -Wshadow -fsanitize=address,undefined -fno-omit-frame-pointer -O1 -g)
        target_link_options(test_w121_c_lastkv_v2_cpu PRIVATE -fsanitize=address,undefined)
    endif()
    add_test(NAME test_w121_c_lastkv_v2_cpu COMMAND test_w121_c_lastkv_v2_cpu)

    add_executable(test_w122b_b_lastkv_v21_routing_cpu tests/test_w122b_b_lastkv_v21_routing_cpu.cpp)
    target_include_directories(test_w122b_b_lastkv_v21_routing_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w122b_b_lastkv_v21_routing_cpu PRIVATE cxx_std_20)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(test_w122b_b_lastkv_v21_routing_cpu PRIVATE
            -UNDEBUG -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer -O1 -g)
        target_link_options(test_w122b_b_lastkv_v21_routing_cpu PRIVATE -fsanitize=address,undefined)
    endif()
    add_test(NAME test_w122b_b_lastkv_v21_routing_cpu COMMAND test_w122b_b_lastkv_v21_routing_cpu)

    add_executable(test_w123_a_lastkv_reclaim_cpu tests/test_w123_a_lastkv_reclaim_cpu.cpp)
    target_include_directories(test_w123_a_lastkv_reclaim_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w123_a_lastkv_reclaim_cpu PRIVATE cxx_std_20)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(test_w123_a_lastkv_reclaim_cpu PRIVATE
            -UNDEBUG -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer -O1 -g)
        target_link_options(test_w123_a_lastkv_reclaim_cpu PRIVATE -fsanitize=address,undefined)
    endif()
    add_test(NAME test_w123_a_lastkv_reclaim_cpu COMMAND test_w123_a_lastkv_reclaim_cpu)

    add_executable(test_w121_a_fastloop_m8_graph_cpu tests/test_w121_a_fastloop_m8_graph_cpu.cpp)
    target_include_directories(test_w121_a_fastloop_m8_graph_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w121_a_fastloop_m8_graph_cpu PRIVATE cxx_std_20)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(test_w121_a_fastloop_m8_graph_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic
            -Wshadow -fsanitize=address,undefined -fno-omit-frame-pointer -O1 -g)
        target_link_options(test_w121_a_fastloop_m8_graph_cpu PRIVATE -fsanitize=address,undefined)
    endif()
    add_test(NAME test_w121_a_fastloop_m8_graph_cpu COMMAND test_w121_a_fastloop_m8_graph_cpu)

    # CPU-only (0% GPU): Wave-123 C 5L Repo-KV slab full scan [0, repo_tokens) + short-chat online-LSE
    # merge. Pure decode helpers (window, regime, graph block) + the real Pro7IpcClient over POSIX SHM
    # against the sidecar's own pro7_exec_cmd (Op 17 / Op 18) on the 60-CTA fiber emulator of
    # test_pro7_sidecar_cpu.cpp; a needle at row 7,500 of a 9,000-row slab, FP64 reference < 2e-6. ASan+UBSan.
    add_executable(test_w123_c_5l_full_repo_decode_cpu tests/test_w123_c_5l_full_repo_decode_cpu.cpp)
    target_include_directories(test_w123_c_5l_full_repo_decode_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/pro7_sidecar ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w123_c_5l_full_repo_decode_cpu PRIVATE cxx_std_20)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(test_w123_c_5l_full_repo_decode_cpu PRIVATE -UNDEBUG -Wall -Wextra -Werror
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O2 -g
            $<$<CXX_COMPILER_ID:Clang>:-Wno-pass-failed>) # device "#pragma unroll" under the sanitizers
        target_link_options(test_w123_c_5l_full_repo_decode_cpu PRIVATE -fsanitize=address,undefined)
    endif()
    target_link_libraries(test_w123_c_5l_full_repo_decode_cpu PRIVATE Threads::Threads rt)
    add_test(NAME test_w123_c_5l_full_repo_decode_cpu COMMAND test_w123_c_5l_full_repo_decode_cpu)


    # CPU-only: Wave-87 Track 4 B=4 V4 stride OOB & effort="none" batch v4_skip + SID64 geometry regression.
    add_executable(test_w87_b4_hang_sid64_none_cpu tests/test_w87_b4_hang_sid64_none_cpu.cpp)
    target_include_directories(test_w87_b4_hang_sid64_none_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    if(NEFON_USE_HIP)
        target_include_directories(test_w87_b4_hang_sid64_none_cpu BEFORE PRIVATE ${NEFON_HIP_COMPAT_DIR})
        target_compile_definitions(test_w87_b4_hang_sid64_none_cpu PRIVATE NEFON_USE_HIP=1 __HIP_PLATFORM_AMD__=1)
        target_link_libraries(test_w87_b4_hang_sid64_none_cpu PRIVATE hip::host Threads::Threads)
    else()
        target_link_libraries(test_w87_b4_hang_sid64_none_cpu PRIVATE Threads::Threads)
    endif()
    add_test(NAME test_w87_b4_hang_sid64_none_cpu COMMAND test_w87_b4_hang_sid64_none_cpu)

    # CPU-only: Wave-89 Track 4 MES-hang / segfault / CPC zero-defect guards.
    add_executable(test_w89_mes_hang_guards_cpu tests/test_w89_mes_hang_guards_cpu.cpp)
    target_include_directories(test_w89_mes_hang_guards_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_link_libraries(test_w89_mes_hang_guards_cpu PRIVATE Threads::Threads)
    add_test(NAME test_w89_mes_hang_guards_cpu COMMAND test_w89_mes_hang_guards_cpu)

    # CPU-only: Wave-89 Track 1 MTP-4b sub-180us draft rocket (NEFON_MTP_W89_TURBO).
    add_executable(test_w89_mtp_sub180us_cpu tests/test_w89_mtp_sub180us_cpu.cpp)
    target_include_directories(test_w89_mtp_sub180us_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w89_mtp_sub180us_cpu COMMAND test_w89_mtp_sub180us_cpu)
    set_tests_properties(test_w89_mtp_sub180us_cpu PROPERTIES
        ENVIRONMENT "W89_SRC_ROOT=${CMAKE_CURRENT_SOURCE_DIR}/..")

    # CPU-only: Wave-89 Track 2 Prefill non-MoE 5500 tok/s opt (NEFON_PREFILL_W89_NONMOE_OPT).
    add_executable(test_w89_prefill_nonmoe_cpu tests/test_w89_prefill_nonmoe_cpu.cpp)
    target_include_directories(test_w89_prefill_nonmoe_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w89_prefill_nonmoe_cpu COMMAND test_w89_prefill_nonmoe_cpu)

    # CPU-only: W92-P1 standalone clamped FP16 QKV GDP-WY prefill (NEFON_GDP_WY_FP16_QKV).
    add_executable(test_w92_prefill_gdp_wy_fp16_qkv_cpu tests/test_w92_prefill_gdp_wy_fp16_qkv_cpu.cpp)
    target_include_directories(test_w92_prefill_gdp_wy_fp16_qkv_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w92_prefill_gdp_wy_fp16_qkv_cpu COMMAND test_w92_prefill_gdp_wy_fp16_qkv_cpu)
    set_tests_properties(test_w92_prefill_gdp_wy_fp16_qkv_cpu PROPERTIES
        ENVIRONMENT "W92_SRC_ROOT=${CMAKE_CURRENT_SOURCE_DIR}/..")

    # CPU-only: Wave-89 Track 3 Schnellspur V4 (2x1/3x1) & TVD=0 sampled burst verify.
    add_executable(test_w89_schnellspur_v4_sampled_cpu tests/test_w89_schnellspur_v4_sampled_cpu.cpp)
    target_include_directories(test_w89_schnellspur_v4_sampled_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w89_schnellspur_v4_sampled_cpu COMMAND test_w89_schnellspur_v4_sampled_cpu)

    # CPU-only: Wave-89 Track 5 M854 int8_sym zero-LDS LM-Head & Router-PhantomFold INT8.
    add_executable(test_w89_m854_int8sym_router_int8_cpu tests/test_w89_m854_int8sym_router_int8_cpu.cpp)
    target_include_directories(test_w89_m854_int8sym_router_int8_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w89_m854_int8sym_router_int8_cpu COMMAND test_w89_m854_int8sym_router_int8_cpu)

    # CPU-only: Wave-91 T1 DraftHead-20K unlock & real-file Core v7.5-S companion parity.
    add_executable(test_w91_draft20k_and_companions_cpu tests/test_w91_draft20k_and_companions_cpu.cpp)
    target_include_directories(test_w91_draft20k_and_companions_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w91_draft20k_and_companions_cpu COMMAND test_w91_draft20k_and_companions_cpu)

    # CPU-only: Wave-93 Track 1 (W93-R2-A) Sound Post-Block-39 V4 3x2 Zero-LMHead Macro-Halt Cert.
    add_executable(test_w93_v4_macro_zero_lmhead_halt_cpu tests/test_w93_v4_macro_zero_lmhead_halt_cpu.cpp)
    target_include_directories(test_w93_v4_macro_zero_lmhead_halt_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w93_v4_macro_zero_lmhead_halt_cpu COMMAND test_w93_v4_macro_zero_lmhead_halt_cpu)

    # CPU-only: W92-P3 (W93_PAD34) DSA sparse prefill MQA 0-ULP parity, DPP/permlanex16, 0-way s_vt[8][34][16].
    add_executable(test_w93_mqa_wmma_cpu tests/test_w93_mqa_wmma_cpu.cpp)
    target_include_directories(test_w93_mqa_wmma_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w93_mqa_wmma_cpu COMMAND test_w93_mqa_wmma_cpu)

    # CPU-only: W94-T3 Prefill 7K-wall ISA opts (MoE W2 global_atomic_add_f32, OpusK2 & wide_res pure-LDS barriers).
    add_executable(test_w94_prefill_7k_wall_cpu tests/test_w94_prefill_7k_wall_cpu.cpp)
    target_include_directories(test_w94_prefill_7k_wall_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_definitions(test_w94_prefill_7k_wall_cpu PRIVATE
        W94_SRC_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(NAME test_w94_prefill_7k_wall_cpu COMMAND test_w94_prefill_7k_wall_cpu)

    # CPU-only: Wave-90 Track 1 Hot-VRAM 335K-501K DSA indexer/MQA rocket (NEFON_DSA_HOT_DECODE_W90_OPT).
    add_executable(test_w90_hot_vram_dsa_idx_mqa_cpu tests/test_w90_hot_vram_dsa_idx_mqa_cpu.cpp)
    target_include_directories(test_w90_hot_vram_dsa_idx_mqa_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w90_hot_vram_dsa_idx_mqa_cpu COMMAND test_w90_hot_vram_dsa_idx_mqa_cpu)

    # CPU-only: Wave-90 Track 3 OpticPak sub-150ms turbo & tok_embeddings 4-KiB zero-copy mmap auto-detect.
    add_executable(test_w90_opticpak_emb_mmap_cpu tests/test_w90_opticpak_emb_mmap_cpu.cpp)
    target_include_directories(test_w90_opticpak_emb_mmap_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    if(NEFON_USE_HIP)
        target_include_directories(test_w90_opticpak_emb_mmap_cpu BEFORE PRIVATE ${NEFON_HIP_COMPAT_DIR})
        target_compile_definitions(test_w90_opticpak_emb_mmap_cpu PRIVATE NEFON_USE_HIP=1 __HIP_PLATFORM_AMD__=1)
        target_link_libraries(test_w90_opticpak_emb_mmap_cpu PRIVATE hip::host)
    endif()
    add_test(NAME test_w90_opticpak_emb_mmap_cpu COMMAND test_w90_opticpak_emb_mmap_cpu)

    # CPU-only: Wave-92 Track 1 W85_PIPE extension (NT=false, HAS_TAIL/HAS_LORA, inline RMSNorm+WHT-128).
    add_executable(test_w92_splitk_pipe_v4_tail_cpu tests/test_w92_splitk_pipe_v4_tail_cpu.cpp)
    target_include_directories(test_w92_splitk_pipe_v4_tail_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w92_splitk_pipe_v4_tail_cpu COMMAND test_w92_splitk_pipe_v4_tail_cpu ${CMAKE_CURRENT_SOURCE_DIR})

    # CPU-only: Wave-92 Track 2 W2 2n cnt==1 a1_lds DEPTH=2 + self-resetting dynamic next_uk work-stealing.
    add_executable(test_w92_moe_w2_dyn_lds_cpu tests/test_w92_moe_w2_dyn_lds_cpu.cpp)
    target_include_directories(test_w92_moe_w2_dyn_lds_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_link_libraries(test_w92_moe_w2_dyn_lds_cpu PRIVATE Threads::Threads)
    add_test(NAME test_w92_moe_w2_dyn_lds_cpu COMMAND test_w92_moe_w2_dyn_lds_cpu)

    # CPU-only: Wave-94 Track 2 Active-LoRA L0-I$ shrink + MTP-4b stack composition matrix.
    add_executable(test_w94_lora_l0i_mtp_compose_cpu tests/test_w94_lora_l0i_mtp_compose_cpu.cpp)
    target_include_directories(test_w94_lora_l0i_mtp_compose_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w94_lora_l0i_mtp_compose_cpu COMMAND test_w94_lora_l0i_mtp_compose_cpu ${CMAKE_CURRENT_SOURCE_DIR})

    # CPU-only: Wave-95 Track 2 (Invention AH) Zero-QKV LoRA cartridge hot-swap KV preservation.
    add_executable(test_w95_lora_zero_qkv_hotswap_cpu tests/test_w95_lora_zero_qkv_hotswap_cpu.cpp)
    target_include_directories(test_w95_lora_zero_qkv_hotswap_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w95_lora_zero_qkv_hotswap_cpu COMMAND test_w95_lora_zero_qkv_hotswap_cpu ${CMAKE_CURRENT_SOURCE_DIR})

    # CPU-only: Wave-95 (Invention X) OpticPak post-prefill NoPE-DSA +ln(m) KV merge.
    add_executable(test_w95_opticpak_logm_kv_merge_cpu tests/test_w95_opticpak_logm_kv_merge_cpu.cpp)
    target_include_directories(test_w95_opticpak_logm_kv_merge_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w95_opticpak_logm_kv_merge_cpu COMMAND test_w95_opticpak_logm_kv_merge_cpu)

    # CPU-only: Wave-97 SpecSplice-K12 + Invention AV (AV-BackSub) Multi-Turn Playwright Visual-Diff.
    add_executable(test_w97_specsplice_av_backsub_cpu tests/test_w97_specsplice_av_backsub_cpu.cpp)
    target_include_directories(test_w97_specsplice_av_backsub_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_definitions(test_w97_specsplice_av_backsub_cpu PRIVATE
        HTTP_SERVER_CPP_PATH="${CMAKE_CURRENT_SOURCE_DIR}/csrc/nemochonk/nemochonk_http_server.cpp"
        ENGINE_CU_PATH="${CMAKE_CURRENT_SOURCE_DIR}/csrc/nemochonk/nemochonk_engine.cu")
    add_test(NAME test_w97_specsplice_av_backsub_cpu COMMAND test_w97_specsplice_av_backsub_cpu)

    # CPU-only: Wave-97 Track 3 (Invention AU) OpticPak Group-128 INT8 v2_quant loader & Mode-A/B GEMM parity.
    add_executable(test_w97_opticpak_au_int8_cpu tests/test_w97_opticpak_au_int8_cpu.cpp)
    target_include_directories(test_w97_opticpak_au_int8_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_link_libraries(test_w97_opticpak_au_int8_cpu PRIVATE Threads::Threads)
    add_test(NAME test_w97_opticpak_au_int8_cpu COMMAND test_w97_opticpak_au_int8_cpu)

    # CPU-only: Wave-96 T2 Zero-New-VRAM In-Place RqBalsa18 2.0M VRAM Index Morph (0-FN + byte budget + boundaries).
    add_executable(test_w96_rqbalsa18_inplace_2m_cpu tests/test_w96_rqbalsa18_inplace_2m_cpu.cpp)
    target_include_directories(test_w96_rqbalsa18_inplace_2m_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w96_rqbalsa18_inplace_2m_cpu COMMAND test_w96_rqbalsa18_inplace_2m_cpu)

    # CPU-only: Wave-96 T3 TKM-MTP + SA-HCB Anti-Loop + Smooth Gumbel alpha_h(T).
    add_executable(test_w96_tkm_mtp_sahcb_gumbel_cpu tests/test_w96_tkm_mtp_sahcb_gumbel_cpu.cpp)
    target_include_directories(test_w96_tkm_mtp_sahcb_gumbel_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w96_tkm_mtp_sahcb_gumbel_cpu COMMAND test_w96_tkm_mtp_sahcb_gumbel_cpu)

    # CPU-only: Wave-97 T1 HSR Horizon-Speculative Retrieval + AK5 Host-RAM GDP3 Excision Ring.
    add_executable(test_w97_hsr_ak5_gdp3_cpu tests/test_w97_hsr_ak5_gdp3_cpu.cpp)
    target_include_directories(test_w97_hsr_ak5_gdp3_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w97_hsr_ak5_gdp3_cpu COMMAND test_w97_hsr_ak5_gdp3_cpu)

    # CPU-only: Wave-133-C Monotone Prefix Oracles (JSON-DFA + Lexed-Lean4-DFA) + AK5 short-span rewind (0 B VRAM).
    add_executable(test_w133_c_ak5_monotone_oracle_cpu tests/test_w133_c_ak5_monotone_oracle_cpu.cpp)
    target_include_directories(test_w133_c_ak5_monotone_oracle_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w133_c_ak5_monotone_oracle_cpu PRIVATE cxx_std_20)
    if(NEFON_USE_HIP)
        target_include_directories(test_w133_c_ak5_monotone_oracle_cpu PRIVATE ${HIP_INCLUDE_DIRS})
    endif()
    if(NOT MSVC)
        target_compile_options(test_w133_c_ak5_monotone_oracle_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic
            -fsanitize=address,undefined -fno-omit-frame-pointer)
        target_link_options(test_w133_c_ak5_monotone_oracle_cpu PRIVATE -fsanitize=address,undefined)
    endif()
    add_test(NAME test_w133_c_ak5_monotone_oracle_cpu COMMAND test_w133_c_ak5_monotone_oracle_cpu)

    # CPU-only: Wave-138-E Pro-VII 16 GiB HBM2 elastic slab + prefetch / effort-router guards (0 B VRAM).
    add_executable(test_w138_e_pro7_elastic_slab_cpu tests/test_w138_e_pro7_elastic_slab_cpu.cpp)
    target_include_directories(test_w138_e_pro7_elastic_slab_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w138_e_pro7_elastic_slab_cpu PRIVATE cxx_std_20)
    target_compile_definitions(test_w138_e_pro7_elastic_slab_cpu PRIVATE
        W138E_SETTINGS_REGISTRY_PATH="${CMAKE_CURRENT_SOURCE_DIR}/include/settings_registry.hpp"
        W138E_PY_SOURCE_PATH="/home/hornung/AI/nemochonk-lab/nemochonk_torch/core_v8_pro7_16gib_elastic_slab_and_prefetch_guard.py")
    if(NOT MSVC)
        target_compile_options(test_w138_e_pro7_elastic_slab_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic
            -fsanitize=address,undefined -fno-omit-frame-pointer)
        target_link_options(test_w138_e_pro7_elastic_slab_cpu PRIVATE -fsanitize=address,undefined)
    endif()
    add_test(NAME test_w138_e_pro7_elastic_slab_cpu COMMAND test_w138_e_pro7_elastic_slab_cpu)

    # CPU-only: Wave-143-D (INV-24A Part 1) Pro-VII kMaxDecodeM=12 zero-tiling unlock + kShmAbiVer=2 guard (0% GPU).
    add_executable(test_w143_d_pro7_m12_abi_cpu tests/test_w143_d_pro7_m12_abi_cpu.cpp)
    target_include_directories(test_w143_d_pro7_m12_abi_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/pro7_sidecar
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w143_d_pro7_m12_abi_cpu PRIVATE cxx_std_20)
    target_link_libraries(test_w143_d_pro7_m12_abi_cpu PRIVATE Threads::Threads rt)
    if(NOT MSVC)
        target_compile_options(test_w143_d_pro7_m12_abi_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic
            -fsanitize=address,undefined -fno-omit-frame-pointer)
        target_link_options(test_w143_d_pro7_m12_abi_cpu PRIVATE -fsanitize=address,undefined)
    endif()
    add_test(NAME test_w143_d_pro7_m12_abi_cpu COMMAND test_w143_d_pro7_m12_abi_cpu)

    # CPU-only: Wave-146-B (N96-H39B) Slotwise-Pro7 DsaDecodeSlotwise=19 + Elastic-16 coordinator + 64 KiB OCuLink P0-preempt (0% GPU).
    add_executable(test_w146_b_slotwise_pro7_and_64k_cpu tests/test_w146_b_slotwise_pro7_and_64k_cpu.cpp)
    target_include_directories(test_w146_b_slotwise_pro7_and_64k_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/pro7_sidecar
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w146_b_slotwise_pro7_and_64k_cpu PRIVATE cxx_std_20)
    target_compile_definitions(test_w146_b_slotwise_pro7_and_64k_cpu PRIVATE UNDEBUG_GUARD=1)
    target_link_libraries(test_w146_b_slotwise_pro7_and_64k_cpu PRIVATE Threads::Threads rt)
    if(NOT MSVC)
        target_compile_options(test_w146_b_slotwise_pro7_and_64k_cpu PRIVATE -UNDEBUG -Wall -Wextra -Werror -Wpedantic
            -fsanitize=address,undefined -fno-omit-frame-pointer)
        target_link_options(test_w146_b_slotwise_pro7_and_64k_cpu PRIVATE -fsanitize=address,undefined)
    endif()
    add_test(NAME test_w146_b_slotwise_pro7_and_64k_cpu COMMAND test_w146_b_slotwise_pro7_and_64k_cpu)

    # CPU-only: Wave-140-A DSA MQA M=12 fused last-CTA split-reduce planner + 0-ULP oracle + graph-replay arrival protocol (0 % GPU).
    add_executable(test_w140_a_dsa_mqa_fused_reduce_cpu tests/test_w140_a_dsa_mqa_fused_reduce_cpu.cpp)
    target_include_directories(test_w140_a_dsa_mqa_fused_reduce_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w140_a_dsa_mqa_fused_reduce_cpu PRIVATE cxx_std_20)
    target_compile_definitions(test_w140_a_dsa_mqa_fused_reduce_cpu PRIVATE
        W140A_SETTINGS_REGISTRY_PATH="${CMAKE_CURRENT_SOURCE_DIR}/include/settings_registry.hpp"
        W140A_KERNELS_CU_PATH="${CMAKE_CURRENT_SOURCE_DIR}/csrc/nemochonk/nemochonk_kernels.cu"
        W140A_GRAPH_ANY_ORDER_PATH="${CMAKE_CURRENT_SOURCE_DIR}/include/graph_any_order.hpp")
    if(NOT MSVC)
        target_compile_options(test_w140_a_dsa_mqa_fused_reduce_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic
            -fsanitize=address,undefined -fno-omit-frame-pointer)
        target_link_options(test_w140_a_dsa_mqa_fused_reduce_cpu PRIVATE -fsanitize=address,undefined)
    endif()
    add_test(NAME test_w140_a_dsa_mqa_fused_reduce_cpu COMMAND test_w140_a_dsa_mqa_fused_reduce_cpu)

    # CPU-only: Wave-98 T1 Outer HSR Macro-Draft/Verify Loop + Dual-CCD 96 MiB 3D V-Cache Co-Indexer.
    add_executable(test_w98_hsr_outer_loop_dualccd_coindex_cpu tests/test_w98_hsr_outer_loop_dualccd_coindex_cpu.cpp)
    target_link_libraries(test_w98_hsr_outer_loop_dualccd_coindex_cpu PRIVATE Threads::Threads)
    target_include_directories(test_w98_hsr_outer_loop_dualccd_coindex_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w98_hsr_outer_loop_dualccd_coindex_cpu COMMAND test_w98_hsr_outer_loop_dualccd_coindex_cpu)

    # CPU-only: Wave-100 T2 APSC-HSR + BLP-Cert (0-FN 100K+ sweep + concurrent overlap) & Tri-Stage BP-CTC (2000-session proof).
    add_executable(test_w100_apsc_hsr_bp_ctc_cpu tests/test_w100_apsc_hsr_bp_ctc_cpu.cpp)
    target_link_libraries(test_w100_apsc_hsr_bp_ctc_cpu PRIVATE Threads::Threads)
    target_include_directories(test_w100_apsc_hsr_bp_ctc_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w100_apsc_hsr_bp_ctc_cpu COMMAND test_w100_apsc_hsr_bp_ctc_cpu)

    # CPU-only: Wave-96 T4 CoW spilled-prefix reuse + Super4096-VRAM 8M + 16T parallel Tekken.
    add_executable(test_w96_cow_prefix_super4096_8m_cpu tests/test_w96_cow_prefix_super4096_8m_cpu.cpp)
    target_link_libraries(test_w96_cow_prefix_super4096_8m_cpu PRIVATE nefon_core Threads::Threads)
    target_include_directories(test_w96_cow_prefix_super4096_8m_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_definitions(test_w96_cow_prefix_super4096_8m_cpu PRIVATE W85_BOX64_STANDALONE_CPU_TEST=1)
    add_test(NAME test_w96_cow_prefix_super4096_8m_cpu COMMAND test_w96_cow_prefix_super4096_8m_cpu)

    # CPU-only: Wave-101 [S1]-[S5] NimbleChonk verified steals (FP64 Horner exp, ReasoningRestore+rewind,
    # SSE4.2 CRC32C + O_DIRECT Pipe, ancestor-superseding GC, protect_recent=3 + mid-tensor CRC32C).
    add_executable(test_w101_nimble_steals_cpu tests/test_w101_nimble_steals_cpu.cpp)
    target_link_libraries(test_w101_nimble_steals_cpu PRIVATE Threads::Threads)
    target_include_directories(test_w101_nimble_steals_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w101_nimble_steals_cpu COMMAND test_w101_nimble_steals_cpu)

    add_executable(test_w105_s2_s5_completion_cpu tests/test_w105_s2_s5_completion_cpu.cpp
        csrc/nemochonk/nemochonk_chat.cpp csrc/tokenizer/tekken_tokenizer.cpp)
    target_include_directories(test_w105_s2_s5_completion_cpu PRIVATE include third_party ${PCRE2_INCLUDE_DIRS})
    target_link_libraries(test_w105_s2_s5_completion_cpu PRIVATE Threads::Threads ${PCRE2_LIBRARIES})
    add_test(NAME test_w105_s2_s5_completion_cpu COMMAND test_w105_s2_s5_completion_cpu)

    # CPU-only: Wave-97 T4 Invention AG (AG-Hybrid-Transport) + B=4 Shared CoW Prefix Tree.
    add_executable(test_w97_ag_transport_b4_cow_cpu tests/test_w97_ag_transport_b4_cow_cpu.cpp)
    target_include_directories(test_w97_ag_transport_b4_cow_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w97_ag_transport_b4_cow_cpu COMMAND test_w97_ag_transport_b4_cow_cpu)

    # CPU-only: Wave-100 T5 AG-Monoid (Contractive Rank-3 Householder-Affine Monoid State Teleportation).
    add_executable(test_w100_ag_monoid_teleport_cpu tests/test_w100_ag_monoid_teleport_cpu.cpp)
    target_include_directories(test_w100_ag_monoid_teleport_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w100_ag_monoid_teleport_cpu COMMAND test_w100_ag_monoid_teleport_cpu)

    # CPU-only: Wave-102 Patch 01 — Invention BP (BP-1S deferred audit + BP-3 Tekken-v15 288 KiB safety LUT)
    # + D6 BN moe_trellis_verify.cu use_hip_dot2 M<=16 bounds check.
    add_executable(test_w102_bp1s_bp3_dot2m16_cpu tests/test_w102_bp1s_bp3_dot2m16_cpu.cpp)
    target_include_directories(test_w102_bp1s_bp3_dot2m16_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w102_bp1s_bp3_dot2m16_cpu COMMAND test_w102_bp1s_bp3_dot2m16_cpu)

    # CPU-only: Wave-108 D — Real GPU BP-1S piggybacked M<=16 TVD=0 execution & rollback tests.
    add_executable(test_w108_d_bp1s_real_exec_cpu tests/test_w108_d_bp1s_real_exec_cpu.cpp)
    target_include_directories(test_w108_d_bp1s_real_exec_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w108_d_bp1s_real_exec_cpu COMMAND test_w108_d_bp1s_real_exec_cpu)

    # CPU-only: Wave-98 T2 Pro VII (16 GiB HBM2) Phase-B POSIX SHM IPC Client & LSE Merge.
    add_executable(test_w98_pro7_phase_b_ipc_cpu tests/test_w98_pro7_phase_b_ipc_cpu.cpp)
    target_include_directories(test_w98_pro7_phase_b_ipc_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/pro7_sidecar)
    target_link_libraries(test_w98_pro7_phase_b_ipc_cpu PRIVATE Threads::Threads rt)
    add_test(NAME test_w98_pro7_phase_b_ipc_cpu COMMAND test_w98_pro7_phase_b_ipc_cpu)

    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NEFON_USE_HIP)
        add_executable(test_pro7_ep2_cpu tests/test_pro7_ep2_cpu.cpp)
        add_test(NAME test_pro7_ep2_cpu COMMAND test_pro7_ep2_cpu)
    endif()

    # CPU-only: Wave-98 T3 binary .tekken.bin cache + idle-gap scheduler + perf-audit header.
    add_executable(test_w98_fastboot_idlegap_perfaudit_cpu tests/test_w98_fastboot_idlegap_perfaudit_cpu.cpp)
    target_link_libraries(test_w98_fastboot_idlegap_perfaudit_cpu PRIVATE nefon_core Threads::Threads)
    target_include_directories(test_w98_fastboot_idlegap_perfaudit_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w98_fastboot_idlegap_perfaudit_cpu COMMAND test_w98_fastboot_idlegap_perfaudit_cpu)

    # CPU-only: Wave-98 T4 WideRes <=2048 MALL tiling (0-ULP parity, <=54 MiB budget, registry) + W96/host-pass guards.
    add_executable(test_w98_mall_wideres_tile_and_hostpass_cpu tests/test_w98_mall_wideres_tile_and_hostpass_cpu.cpp)
    target_include_directories(test_w98_mall_wideres_tile_and_hostpass_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w98_mall_wideres_tile_and_hostpass_cpu COMMAND test_w98_mall_wideres_tile_and_hostpass_cpu)

    # CPU-only: Wave-99 Patch 01 Invention AW (SPRT-Latent-Backtrack) + UAM-Tree x WSS-MoE (A3B2).
    add_executable(test_w99_sprt_backtrack_uam_tree_cpu tests/test_w99_sprt_backtrack_uam_tree_cpu.cpp)
    target_include_directories(test_w99_sprt_backtrack_uam_tree_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w99_sprt_backtrack_uam_tree_cpu COMMAND test_w99_sprt_backtrack_uam_tree_cpu)

    # CPU-only: Wave-99 Patch 02 Invention AX (Async Pro VII W8A16 Vision) + B=4 Multi-Agent Studio Unlocks.
    add_executable(test_w99_pro7_async_ax_b4_unlock_cpu tests/test_w99_pro7_async_ax_b4_unlock_cpu.cpp)
    target_link_libraries(test_w99_pro7_async_ax_b4_unlock_cpu PRIVATE Threads::Threads)
    target_include_directories(test_w99_pro7_async_ax_b4_unlock_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w99_pro7_async_ax_b4_unlock_cpu COMMAND test_w99_pro7_async_ax_b4_unlock_cpu)

    # CPU-only: Wave-99 W99-Carbon-2 7 P0/P1 audit fixes + P2-1 regression suite.
    add_executable(test_w99_carbon2_p0_fixes_cpu tests/test_w99_carbon2_p0_fixes_cpu.cpp)
    target_link_libraries(test_w99_carbon2_p0_fixes_cpu PRIVATE Threads::Threads)
    target_include_directories(test_w99_carbon2_p0_fixes_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w99_carbon2_p0_fixes_cpu COMMAND test_w99_carbon2_p0_fixes_cpu)

    # CPU-only: Wave-100 Patch 01 (100% 96 MiB MALL closure policy + Real-File LeapStep macro_r1_to_r2 + Invention BC/BD Tool-Span-Tombstone).
    add_executable(test_w100_mall_leapstep_tombstone_cpu tests/test_w100_mall_leapstep_tombstone_cpu.cpp)
    target_include_directories(test_w100_mall_leapstep_tombstone_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w100_mall_leapstep_tombstone_cpu COMMAND test_w100_mall_leapstep_tombstone_cpu)

    # CPU-only: Wave-100 Patch 03 B=4 Two-Bucket Hybrid MoE parity + MSWF-XUC water-filling + Anchor-Protected WSS-MoE.
    add_executable(test_w100_b4_hybrid_moe_mswf_cpu tests/test_w100_b4_hybrid_moe_mswf_cpu.cpp)
    target_compile_definitions(test_w100_b4_hybrid_moe_mswf_cpu PRIVATE W100_B4_HYBRID_MOE_CPU_ONLY=1)
    target_include_directories(test_w100_b4_hybrid_moe_mswf_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w100_b4_hybrid_moe_mswf_cpu COMMAND test_w100_b4_hybrid_moe_mswf_cpu)

    # CPU-only: Wave-100 P04 prefill 10K+ walls (SB=8192 + BM=32/64 IU8 + GDP-WY from_prep + SDMA0 + P-WSS-MoE).
    add_executable(test_w100_prefill_walls_sdma_cpu tests/test_w100_prefill_walls_sdma_cpu.cpp)
    target_include_directories(test_w100_prefill_walls_sdma_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w100_prefill_walls_sdma_cpu COMMAND test_w100_prefill_walls_sdma_cpu)

    # CPU-only: Wave-106 prefill fixes (Pro VII async stream upload, v4 tail snap align, 72 MiB MoE scratch).
    add_executable(test_w106_prefill_fixes_cpu tests/test_w106_prefill_fixes_cpu.cpp)
    target_include_directories(test_w106_prefill_fixes_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/pro7_sidecar)
    target_link_libraries(test_w106_prefill_fixes_cpu PRIVATE Threads::Threads rt)
    add_test(NAME test_w106_prefill_fixes_cpu COMMAND test_w106_prefill_fixes_cpu)

    # CPU-only: Wave-106 Track 4 (:answer LoRA MQA_VRAM_STAGE gate, trailing [/INST] split, pageable-8M unlocks).
    add_executable(test_w106_t4_lora_pageable_cpu tests/test_w106_t4_lora_pageable_cpu.cpp)
    target_include_directories(test_w106_t4_lora_pageable_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w106_t4_lora_pageable_cpu COMMAND test_w106_t4_lora_pageable_cpu)

    # CPU-only: Wave-136-D CONTRACT_13 conformal joint think-stopper (0 B VRAM).
    add_executable(test_w136_d_conformal_think_stopper_cpu tests/test_w136_d_conformal_think_stopper_cpu.cpp)
    target_include_directories(test_w136_d_conformal_think_stopper_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w136_d_conformal_think_stopper_cpu COMMAND test_w136_d_conformal_think_stopper_cpu)

    # CPU-only: Wave-138-B CONTRACT_14 GDP-H3 fork planner + B=4 IsoTopK guard + per-row 2-LoRA router.
    # Pure C++20, 0% GPU, ASan+UBSan. Python-parity vectors generated from
    # nemochonk_torch/core_v8_gdph3_fork_and_perrow_2lora_router.py.
    add_executable(test_w138_b_gdph3_fork_2lora_cpu tests/test_w138_b_gdph3_fork_2lora_cpu.cpp)
    target_include_directories(test_w138_b_gdph3_fork_2lora_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w138_b_gdph3_fork_2lora_cpu PRIVATE cxx_std_20)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(test_w138_b_gdph3_fork_2lora_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic
            -fsanitize=address,undefined -fno-omit-frame-pointer -O1 -g)
        target_link_options(test_w138_b_gdph3_fork_2lora_cpu PRIVATE -fsanitize=address,undefined)
    endif()
    add_test(NAME test_w138_b_gdph3_fork_2lora_cpu COMMAND test_w138_b_gdph3_fork_2lora_cpu
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/w138_b_parity_vectors.json)

    # CPU-only: Wave-139-B / CONTRACT_16 same-prefix KV-dedup TVD=0 guard,
    # DFlash 4-way acceptance gate, and W137 zero-sync/ragged/SVD hard guards.
    # Pure C++20, 0% GPU, ASan+UBSan. Python-parity vectors generated from
    # nemochonk_torch/core_v8_sameprefix_kvdedup_dflash_and_w137_guards.py (importlib).
    add_executable(test_w139_b_sameprefix_dflash_guards_cpu tests/test_w139_b_sameprefix_dflash_guards_cpu.cpp)
    target_include_directories(test_w139_b_sameprefix_dflash_guards_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w139_b_sameprefix_dflash_guards_cpu PRIVATE cxx_std_20)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(test_w139_b_sameprefix_dflash_guards_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic
            -fsanitize=address,undefined -fno-omit-frame-pointer -O1 -g)
        target_link_options(test_w139_b_sameprefix_dflash_guards_cpu PRIVATE -fsanitize=address,undefined)
    endif()
    add_test(NAME test_w139_b_sameprefix_dflash_guards_cpu COMMAND test_w139_b_sameprefix_dflash_guards_cpu)

    # CPU-only: Wave-139-C CONTRACT_17 (GDP-H3 FP8 fork + HotPerm cadence) + CONTRACT_18 (W138-F VRAM drift self-healer parity).
    # Pure C++20, 0% GPU, ASan+UBSan. Python-parity vectors generated from BOTH Python modules via importlib.
    add_executable(test_w139_c_fp8fork_and_healer_contract_cpu tests/test_w139_c_fp8fork_and_healer_contract_cpu.cpp)
    target_include_directories(test_w139_c_fp8fork_and_healer_contract_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w139_c_fp8fork_and_healer_contract_cpu PRIVATE cxx_std_20)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(test_w139_c_fp8fork_and_healer_contract_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic
            -fsanitize=address,undefined -fno-omit-frame-pointer -O1 -g)
        target_link_options(test_w139_c_fp8fork_and_healer_contract_cpu PRIVATE -fsanitize=address,undefined)
    endif()
    add_test(NAME test_w139_c_fp8fork_and_healer_contract_cpu COMMAND test_w139_c_fp8fork_and_healer_contract_cpu
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/w139_c_parity_vectors.json
        ${CMAKE_CURRENT_SOURCE_DIR}/include/settings_registry.hpp)

    # CPU-only: Wave-140-E CONTRACT_21 (draft surprise alarm + Cap top-k drop + 4x256K KV slab)
    # + CONTRACT_23 (3.443B 7-wave K*_strict=63 MALL gate + ST06 two-pass + W140 lever rank).
    # Pure C++20, 0% GPU, ASan+UBSan. Python-parity vectors generated from BOTH Python modules via importlib
    # (core_v8_draft_surprise_alarm_and_cap_topk.py + core_v8_7wave_344b_top63_and_w140_lever_gate.py).
    add_executable(test_w140_e_contracts_21_23_cpu tests/test_w140_e_contracts_21_23_cpu.cpp)
    target_include_directories(test_w140_e_contracts_21_23_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w140_e_contracts_21_23_cpu PRIVATE cxx_std_20)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(test_w140_e_contracts_21_23_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic
            -fsanitize=address,undefined -fno-omit-frame-pointer -O1 -g)
        target_link_options(test_w140_e_contracts_21_23_cpu PRIVATE -fsanitize=address,undefined)
    endif()
    add_test(NAME test_w140_e_contracts_21_23_cpu COMMAND test_w140_e_contracts_21_23_cpu
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/w140_e_parity_vectors.json
        ${CMAKE_CURRENT_SOURCE_DIR}/include/settings_registry.hpp)

    # CPU-only: Wave-141-C CONTRACT_20 (B=4 MTP K2/K3 exact threshold law + W138-G occupancy /
    # measured 1:1 A-B silicon gate + mixed-k57 L3 mall comparison) + CONTRACT_24 (Delta-KV
    # hidden-step policy + GDP-H3 FP8 -60.4 MiB net saving + 28 KiB think-only router bias +
    # $0 bare-Lean 4.37.1 RLVR). Pure C++20, 0% GPU, ASan+UBSan. Python-parity vectors generated
    # from BOTH Python contract modules via importlib (PYTHONDONTWRITEBYTECODE=1).
    add_executable(test_w141_c_contracts_20_24_cpu tests/test_w141_c_contracts_20_24_cpu.cpp)
    target_include_directories(test_w141_c_contracts_20_24_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w141_c_contracts_20_24_cpu PRIVATE cxx_std_20)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(test_w141_c_contracts_20_24_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic
            -fsanitize=address,undefined -fno-omit-frame-pointer -O1 -g)
        target_link_options(test_w141_c_contracts_20_24_cpu PRIVATE -fsanitize=address,undefined)
    endif()
    add_test(NAME test_w141_c_contracts_20_24_cpu COMMAND test_w141_c_contracts_20_24_cpu
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/w141_c_parity_vectors.json
        ${CMAKE_CURRENT_SOURCE_DIR}/include/settings_registry.hpp)

    # CPU-only: Wave-141-D / CONTRACT_22 W139-E SYSFS KFD-drift pool-reset guard + ST06 exact
    # tail-bucket sparse Top-K QAD (K gate, 4/3 ceiling) + token focusing/replay/Spot Young-Daly
    # + W139 B=4 roofline and PCIe x4 6.2 GB/s wire cap. Pure C++20, 0% GPU, ASan+UBSan.
    # Python-parity vectors generated from
    # nemochonk_torch/core_v8_st06_sparse_qad_and_sysfs_drift_guard.py (importlib).
    add_executable(test_w141_d_contract_22_cpu tests/test_w141_d_contract_22_cpu.cpp)
    target_include_directories(test_w141_d_contract_22_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w141_d_contract_22_cpu PRIVATE cxx_std_20)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(test_w141_d_contract_22_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w141_d_contract_22_cpu PRIVATE -fsanitize=address,undefined)
    endif()
    add_test(NAME test_w141_d_contract_22_cpu COMMAND test_w141_d_contract_22_cpu
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/w141_d_parity_vectors.json
        ${CMAKE_CURRENT_SOURCE_DIR}/include/settings_registry.hpp)

    # CPU-only: Wave-141-F / CONTRACT_25 (N83-Pi129 Wave-140 roofline + Top-62 MALL lock +
    # ST06 Policy A/B/C + Lean W*). Pure C++20, 0% GPU, 0 B VRAM, ASan+UBSan.
    # Python-parity vectors generated from nemochonk_torch/core_v8_w140_joint_roofline_and_top62_lock.py
    # via importlib (canonical self_test audit_sha256 = 1e95a8f0...304020).
    add_executable(test_w141_f_contract_25_cpu tests/test_w141_f_contract_25_cpu.cpp)
    target_include_directories(test_w141_f_contract_25_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w141_f_contract_25_cpu PRIVATE cxx_std_20)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(test_w141_f_contract_25_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic
            -fsanitize=address,undefined -fno-omit-frame-pointer -O1 -g)
        target_link_options(test_w141_f_contract_25_cpu PRIVATE -fsanitize=address,undefined)
    endif()
    add_test(NAME test_w141_f_contract_25_cpu COMMAND test_w141_f_contract_25_cpu
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/w141_f_parity_vectors.json
        ${CMAKE_CURRENT_SOURCE_DIR}/include/settings_registry.hpp)

    # CPU-only: Wave-142-C / CONTRACT_26 (W140-C 24 h zero-drift heal + GDPH3-FP8 portfolio
    # A/B/C + $0 bare Lean 4.37.1 curriculum and J(k,p) information-gain scheduler) and
    # CONTRACT_27 (Pro-VII async coprocessor roles A/B/C + KV 6.20M->4.50M slab ledger +
    # W140-D shape Pareto B1..B5 + DE/EN QAD minimax + CWE-532 redaction).
    # Pure C++20, 0 % GPU, 0 B VRAM, ASan+UBSan. Python-parity vectors generated from BOTH
    # CONTRACT modules via importlib with PYTHONDONTWRITEBYTECODE=1
    # (core_v8_w140c_24h_heal_fp8_portfolio_and_lean180.py audit_sha256 e7a477e4...,
    #  core_v8_pro7_async_coproc_w140d_and_deen_minimax.py audit_sha256 94f4c3cb...).
    add_executable(test_w142_c_contracts_26_27_cpu tests/test_w142_c_contracts_26_27_cpu.cpp)
    target_include_directories(test_w142_c_contracts_26_27_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w142_c_contracts_26_27_cpu PRIVATE cxx_std_20)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(test_w142_c_contracts_26_27_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic
            -fsanitize=address,undefined -fno-omit-frame-pointer -O1 -g)
        target_link_options(test_w142_c_contracts_26_27_cpu PRIVATE -fsanitize=address,undefined)
    endif()
    add_test(NAME test_w142_c_contracts_26_27_cpu COMMAND test_w142_c_contracts_26_27_cpu
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/w142_c_parity_vectors.json
        ${CMAKE_CURRENT_SOURCE_DIR}/include/settings_registry.hpp)

    # CPU-only: Wave-106 Track 6 (persistent-mode [TOOL_CALLS] 1-token peek).
    add_executable(test_w106_t6_persistent_tool_peek_cpu tests/test_w106_t6_persistent_tool_peek_cpu.cpp)
    target_link_libraries(test_w106_t6_persistent_tool_peek_cpu PRIVATE nefon_core Threads::Threads)
    target_include_directories(test_w106_t6_persistent_tool_peek_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w106_t6_persistent_tool_peek_cpu COMMAND test_w106_t6_persistent_tool_peek_cpu)

    # CPU-only: Wave-106 Track 9 (graph trunk scratch narrow + graph_lora_fusion bugfix).
    add_executable(test_w106_t9_barrier_compress_cpu tests/test_w106_t9_barrier_compress_cpu.cpp)
    target_include_directories(test_w106_t9_barrier_compress_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w106_t9_barrier_compress_cpu COMMAND test_w106_t9_barrier_compress_cpu)

    # CPU-only: Wave-106 Track 10 (V4 multi-CTA bridges + MALL shexp reuse).
    add_executable(test_w106_t10_v4_multicta_mall_cpu tests/test_w106_t10_v4_multicta_mall_cpu.cpp)
    target_include_directories(test_w106_t10_v4_multicta_mall_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    if(NEFON_USE_HIP)
        target_include_directories(test_w106_t10_v4_multicta_mall_cpu BEFORE PRIVATE ${NEFON_HIP_COMPAT_DIR})
        target_compile_definitions(test_w106_t10_v4_multicta_mall_cpu PRIVATE NEFON_USE_HIP=1 __HIP_PLATFORM_AMD__=1)
        target_link_libraries(test_w106_t10_v4_multicta_mall_cpu PRIVATE hip::host)
    endif()
    add_test(NAME test_w106_t10_v4_multicta_mall_cpu COMMAND test_w106_t10_v4_multicta_mall_cpu)

    # CPU-only: Wave-106 Track 11 (sticky auto-LoRA router, tool-safe :answer phase, 450-MemCards BM25 injector).
    add_executable(test_w106_t11_auto_lora_memcards_cpu tests/test_w106_t11_auto_lora_memcards_cpu.cpp)
    target_include_directories(test_w106_t11_auto_lora_memcards_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w106_t11_auto_lora_memcards_cpu COMMAND test_w106_t11_auto_lora_memcards_cpu)

    # CPU-only: Wave-106 Track 12 (SSE queue keepalive + WS-normalized content loop breaker).
    add_executable(test_w106_t12_sse_keepalive_loop_cpu tests/test_w106_t12_sse_keepalive_loop_cpu.cpp)
    target_link_libraries(test_w106_t12_sse_keepalive_loop_cpu PRIVATE nefon_core Threads::Threads)
    target_include_directories(test_w106_t12_sse_keepalive_loop_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w106_t12_sse_keepalive_loop_cpu COMMAND test_w106_t12_sse_keepalive_loop_cpu)

    # CPU-only: Wave-109 Opus mutated-suffix / short-motif content loop-breaker (Prong 5).
    add_executable(test_w109_mutated_suffix_loop_cpu tests/test_w109_mutated_suffix_loop_cpu.cpp)
    target_link_libraries(test_w109_mutated_suffix_loop_cpu PRIVATE nefon_core Threads::Threads)
    target_include_directories(test_w109_mutated_suffix_loop_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w109_mutated_suffix_loop_cpu COMMAND test_w109_mutated_suffix_loop_cpu ${CMAKE_CURRENT_SOURCE_DIR}/..)

    # CPU-only: Wave-118 Track C [THINK] loop hard-close escalation (post-anchor latch, long-period
    # block loop, 1..3-token motif streak, NEFON_THINK_SAFETY_MAX_TOKENS).
    add_executable(test_w118_c_think_loop_hardclose_cpu tests/test_w118_c_think_loop_hardclose_cpu.cpp)
    target_link_libraries(test_w118_c_think_loop_hardclose_cpu PRIVATE nefon_core Threads::Threads)
    target_include_directories(test_w118_c_think_loop_hardclose_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w118_c_think_loop_hardclose_cpu COMMAND test_w118_c_think_loop_hardclose_cpu ${CMAKE_CURRENT_SOURCE_DIR}/..)

    # CPU-only: Wave-110 Track D linear INT4 idx stage planner (233K..1.3M rows), GDP snapshot host
    # fallback planner, solo-B4 KV mirror step eligibility truth table, settings registry.
    add_executable(test_w110_d_linear_idx_stage_cpu tests/test_w110_d_linear_idx_stage_cpu.cpp)
    target_link_libraries(test_w110_d_linear_idx_stage_cpu PRIVATE Threads::Threads)
    target_include_directories(test_w110_d_linear_idx_stage_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w110_d_linear_idx_stage_cpu COMMAND test_w110_d_linear_idx_stage_cpu)

    # CPU-only: Wave-107 Track 1 (B=4 persistent_mode batching + transactional tool peek).
    add_executable(test_w107_t1_b4_persistent_batch_cpu tests/test_w107_t1_b4_persistent_batch_cpu.cpp)
    target_link_libraries(test_w107_t1_b4_persistent_batch_cpu PRIVATE nefon_core Threads::Threads)
    target_include_directories(test_w107_t1_b4_persistent_batch_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w107_t1_b4_persistent_batch_cpu COMMAND test_w107_t1_b4_persistent_batch_cpu)

    # CPU-only: Wave-107 Track 2 (quoted [/THINK] leak guard + stray special [/THINK] suppression).
    add_executable(test_w107_t2_think_quoted_close_cpu tests/test_w107_t2_think_quoted_close_cpu.cpp)
    target_link_libraries(test_w107_t2_think_quoted_close_cpu PRIVATE nefon_core Threads::Threads)
    target_include_directories(test_w107_t2_think_quoted_close_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w107_t2_think_quoted_close_cpu COMMAND test_w107_t2_think_quoted_close_cpu)

    add_executable(test_w124_b2_idle_sleep_cpu tests/test_w124_b2_idle_sleep_cpu.cpp)
    target_include_directories(test_w124_b2_idle_sleep_cpu PRIVATE include pro7_sidecar)
    target_link_libraries(test_w124_b2_idle_sleep_cpu PRIVATE Threads::Threads)
    add_test(NAME test_w124_b2_idle_sleep_cpu COMMAND test_w124_b2_idle_sleep_cpu)
    set_tests_properties(test_w124_b2_idle_sleep_cpu PROPERTIES TIMEOUT 30)

    # CPU-only: Wave-108-A Pro VII B=4 4x1.55M HBM2 multi-slot, 4096-row chunking, reconnect, ROLM R2, prefill offload.
    add_executable(test_w108_a_pro7_b4_longctx_cpu tests/test_w108_a_pro7_b4_longctx_cpu.cpp)
    target_include_directories(test_w108_a_pro7_b4_longctx_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/pro7_sidecar
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_link_libraries(test_w108_a_pro7_b4_longctx_cpu PRIVATE Threads::Threads rt)
    add_test(NAME test_w108_a_pro7_b4_longctx_cpu COMMAND test_w108_a_pro7_b4_longctx_cpu)

    # CPU-only: Wave-118-A NEFON_PRO7_LAZY_TRUNCATE eager-vs-lazy KV parity over real SHM rings.
    add_executable(test_w118_a_pro7_lazy_truncate_cpu tests/test_w118_a_pro7_lazy_truncate_cpu.cpp)
    target_include_directories(test_w118_a_pro7_lazy_truncate_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/pro7_sidecar
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_link_libraries(test_w118_a_pro7_lazy_truncate_cpu PRIVATE Threads::Threads rt)
    add_test(NAME test_w118_a_pro7_lazy_truncate_cpu COMMAND test_w118_a_pro7_lazy_truncate_cpu)

    add_executable(test_w119b_a_pro7_prefix_skip_cpu tests/test_w119b_a_pro7_prefix_skip_cpu.cpp)
    target_include_directories(test_w119b_a_pro7_prefix_skip_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(test_w119b_a_pro7_prefix_skip_cpu PRIVATE cxx_std_20)
    add_test(NAME test_w119b_a_pro7_prefix_skip_cpu COMMAND test_w119b_a_pro7_prefix_skip_cpu)

    add_executable(test_w122b_a_prefix_skip_lazy_compat_cpu tests/test_w122b_a_prefix_skip_lazy_compat_cpu.cpp)
    target_include_directories(test_w122b_a_prefix_skip_lazy_compat_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/pro7_sidecar)
    target_compile_features(test_w122b_a_prefix_skip_lazy_compat_cpu PRIVATE cxx_std_20)
    target_compile_options(test_w122b_a_prefix_skip_lazy_compat_cpu PRIVATE -Wall -Wextra -Werror
        -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all -O1 -g -gdwarf-4)
    target_link_options(test_w122b_a_prefix_skip_lazy_compat_cpu PRIVATE -fsanitize=address,undefined)
    target_link_libraries(test_w122b_a_prefix_skip_lazy_compat_cpu PRIVATE Threads::Threads rt)
    add_test(NAME test_w122b_a_prefix_skip_lazy_compat_cpu COMMAND test_w122b_a_prefix_skip_lazy_compat_cpu)

    # CPU-only ASan+UBSan -Werror: Wave-120 Track B (HTTP reset_before_prefill deferral into
    # eval_prefill_impl for W119b-A + stage_d2h split telemetry + SIGUSR1 live-deadlock stack dump).
    # Includes nemochonk_http_server.hpp, so it needs the HIP compat shim and the HIP headers (host-only).
    add_executable(test_w120_b_prefix_skip_http_and_diag_cpu tests/test_w120_b_prefix_skip_http_and_diag_cpu.cpp)
    target_include_directories(test_w120_b_prefix_skip_http_and_diag_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/pro7_sidecar
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w120_b_prefix_skip_http_and_diag_cpu PRIVATE cxx_std_20)
    if(NEFON_USE_HIP)
        target_include_directories(test_w120_b_prefix_skip_http_and_diag_cpu BEFORE PRIVATE ${NEFON_HIP_COMPAT_DIR})
        target_compile_definitions(test_w120_b_prefix_skip_http_and_diag_cpu PRIVATE NEFON_USE_HIP=1 __HIP_PLATFORM_AMD__=1)
        target_link_libraries(test_w120_b_prefix_skip_http_and_diag_cpu PRIVATE hip::host)
    else()
        target_link_libraries(test_w120_b_prefix_skip_http_and_diag_cpu PRIVATE CUDA::cudart)
    endif()
    target_compile_options(test_w120_b_prefix_skip_http_and_diag_cpu PRIVATE -Wall -Wextra -Werror
        -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all -O1 -g -gdwarf-4)
    target_link_options(test_w120_b_prefix_skip_http_and_diag_cpu PRIVATE -fsanitize=address,undefined)
    target_link_libraries(test_w120_b_prefix_skip_http_and_diag_cpu PRIVATE Threads::Threads rt)
    add_test(NAME test_w120_b_prefix_skip_http_and_diag_cpu COMMAND test_w120_b_prefix_skip_http_and_diag_cpu)

    # CPU-only: Wave-114 P0 (Opus audit) B=4 unlock cap clamp + Pro VII batch crossover.
    set(_w114_inc "${CMAKE_CURRENT_BINARY_DIR}/w114_policy.inc")
    add_custom_command(OUTPUT "${_w114_inc}"
        COMMAND python3 -c "import pathlib, sys; txt = pathlib.Path(sys.argv[1]).read_text(); pathlib.Path(sys.argv[2]).write_text(txt.split('// [W114_POLICY_BEGIN]')[1].split('// [W114_POLICY_END]')[0])"
            "${CMAKE_CURRENT_SOURCE_DIR}/include/nemochonk_engine.hpp" "${_w114_inc}"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/include/nemochonk_engine.hpp" VERBATIM)
    add_executable(test_w114_opus_p0_cpu tests/test_w114_opus_p0_cpu.cpp "${_w114_inc}")
    target_include_directories(test_w114_opus_p0_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/pro7_sidecar
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party
        ${CMAKE_CURRENT_BINARY_DIR})
    target_link_libraries(test_w114_opus_p0_cpu PRIVATE Threads::Threads rt)
    add_test(NAME test_w114_opus_p0_cpu COMMAND test_w114_opus_p0_cpu)

    # CPU-only: Wave-115 P0 (Opus-1) W49A spilled B=4 host-idx stride (real AVX-512 indexer, 4 slots x
    # pos 68,285, legacy corruption repro vs fixed vs brute-force top-k) + per-slot decode clock. ASan+UBSan.
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64" AND (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang"))
        add_executable(test_w115_opus1_b4_spill_cpu tests/test_w115_opus1_b4_spill_cpu.cpp)
        target_include_directories(test_w115_opus1_b4_spill_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_compile_features(test_w115_opus1_b4_spill_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w115_opus1_b4_spill_cpu PRIVATE -march=native -Wall -Wextra -Werror -Wpedantic
            -fsanitize=address,undefined -fno-omit-frame-pointer -O1 -g)
        target_link_options(test_w115_opus1_b4_spill_cpu PRIVATE -fsanitize=address,undefined)
        target_link_libraries(test_w115_opus1_b4_spill_cpu PRIVATE Threads::Threads)
        add_test(NAME test_w115_opus1_b4_spill_cpu COMMAND test_w115_opus1_b4_spill_cpu)
    endif()
    # CPU-only: Wave-117 Track A opt-in NEFON_B4_SPILL_GPU_IDX gate (W49A spilled B=4 GPU idx scan on the
    # native pinned pool): 4 slots x pos 68,285 isolation vs real AVX-512 host indexer, stride-0 guard,
    # default-OFF branch invariance, +0 B VRAM. ASan+UBSan.
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64" AND (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang"))
        add_executable(test_w117_a_b4_gpu_idx_cpu tests/test_w117_a_b4_gpu_idx_cpu.cpp)
        target_include_directories(test_w117_a_b4_gpu_idx_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_compile_features(test_w117_a_b4_gpu_idx_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w117_a_b4_gpu_idx_cpu PRIVATE -march=native -Wall -Wextra -Werror -Wpedantic
            -fsanitize=address,undefined -fno-omit-frame-pointer -O1 -g)
        target_link_options(test_w117_a_b4_gpu_idx_cpu PRIVATE -fsanitize=address,undefined)
        target_link_libraries(test_w117_a_b4_gpu_idx_cpu PRIVATE Threads::Threads)
        add_test(NAME test_w117_a_b4_gpu_idx_cpu COMMAND test_w117_a_b4_gpu_idx_cpu)
    endif()
    # CPU-only: Wave-123-E (Astra Rank A+B) opt-in NEFON_B4_LOCAL_TOPK_REUSE (idle Pro VII multi-slot
    # no longer vetoes the local V4 m=1 top-K stash; 24 -> 8 PCIe index scans) + NEFON_B4_ACTIVE_LEN_SCAN_GRID
    # (spilled B=4 stream-index grid right-sized from the live row length instead of the 2,097,152 slot cap):
    # route truth table, legacy bit-for-bit veto, stash contract, grid sizing + bit-exact top-K, registry. ASan+UBSan, -Werror.
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64" AND (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang"))
        add_executable(test_w124_a2_decode_rocket_cpu tests/test_w124_a2_decode_rocket_cpu.cpp)
        target_include_directories(test_w124_a2_decode_rocket_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_compile_features(test_w124_a2_decode_rocket_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w124_a2_decode_rocket_cpu PRIVATE -Wall -Wextra -Werror -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w124_a2_decode_rocket_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w124_a2_decode_rocket_cpu COMMAND test_w124_a2_decode_rocket_cpu)

        add_executable(test_w123_e_b4_reuse_and_grid_cpu tests/test_w123_e_b4_reuse_and_grid_cpu.cpp)
        target_include_directories(test_w123_e_b4_reuse_and_grid_cpu PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/pro7_sidecar)
        target_compile_features(test_w123_e_b4_reuse_and_grid_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w123_e_b4_reuse_and_grid_cpu PRIVATE -Wall -Wextra -Werror -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w123_e_b4_reuse_and_grid_cpu PRIVATE -fsanitize=address,undefined)
        target_link_libraries(test_w123_e_b4_reuse_and_grid_cpu PRIVATE Threads::Threads rt)
        add_test(NAME test_w123_e_b4_reuse_and_grid_cpu COMMAND test_w123_e_b4_reuse_and_grid_cpu)
    endif()
    # CPU-only: Wave-119 Track A solo 432K spilled turn -> Hot-VRAM re-arm -> B=4 4x68K slot0 state scrub
    # (real AVX-512 indexer + superblock registry, legacy leak repro vs fixed vs fresh boot). ASan+UBSan.
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64" AND (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang"))
        add_executable(test_w119_a_solo432k_to_b4_slot0_cpu tests/test_w119_a_solo432k_to_b4_slot0_cpu.cpp)
        target_include_directories(test_w119_a_solo432k_to_b4_slot0_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_compile_features(test_w119_a_solo432k_to_b4_slot0_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w119_a_solo432k_to_b4_slot0_cpu PRIVATE -march=native -Wall -Wextra -Werror -Wpedantic
            -fsanitize=address,undefined -fno-omit-frame-pointer -O1 -g)
        target_link_options(test_w119_a_solo432k_to_b4_slot0_cpu PRIVATE -fsanitize=address,undefined)
        target_link_libraries(test_w119_a_solo432k_to_b4_slot0_cpu PRIVATE Threads::Threads)
        add_test(NAME test_w119_a_solo432k_to_b4_slot0_cpu COMMAND test_w119_a_solo432k_to_b4_slot0_cpu)
    endif()
    # CPU-only: Wave-123 Track F (Astra 6.3 High Rank C) NEFON_B4_SPILLED_VERIFY_GRAPH: default-OFF
    # equivalence with d6f3021, fail-closed eligibility matrix (W117 GPU idx, mapped pointers, no CPU MQA,
    # actual Pro VII dispatch: M=12 passes / M=4 above crossover fails closed), graph-key uniqueness +
    # LRU/rearm/stride invalidation, telemetry, and a static no-sync/capture-safety audit of the engine
    # source. ASan+UBSan, -UNDEBUG (asserts on).
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64" AND (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang"))
        add_executable(test_w123_f_b4_spilled_graphs_cpu tests/test_w123_f_b4_spilled_graphs_cpu.cpp)
        target_include_directories(test_w123_f_b4_spilled_graphs_cpu PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/pro7_sidecar
            ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
        target_compile_features(test_w123_f_b4_spilled_graphs_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w123_f_b4_spilled_graphs_cpu PRIVATE -march=native -UNDEBUG -Wall -Wextra -Werror -Wpedantic
            -fsanitize=address,undefined -fno-omit-frame-pointer -O1 -g)
        target_link_options(test_w123_f_b4_spilled_graphs_cpu PRIVATE -fsanitize=address,undefined)
        target_link_libraries(test_w123_f_b4_spilled_graphs_cpu PRIVATE Threads::Threads)
        add_test(NAME test_w123_f_b4_spilled_graphs_cpu COMMAND test_w123_f_b4_spilled_graphs_cpu)

        # CPU-only: Wave-125-B per-slot SpecDepth + V4 m=2..k active-row compaction (NEFON_B4_PER_ROW_SPECDEPTH)
        # + DSA K4V2 gather stash (NEFON_B4_KV_GATHER_STASH): decision table, cg_ass NoDraft rescue,
        # compaction/scatter round trip, stash addressing bit-identity, d_shared_big_ lifetime proof, registry.
        # ASan+UBSan, -Werror.
        add_executable(test_w125_b_specdepth_kvstash_cpu tests/test_w125_b_specdepth_kvstash_cpu.cpp)
        target_include_directories(test_w125_b_specdepth_kvstash_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_compile_features(test_w125_b_specdepth_kvstash_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w125_b_specdepth_kvstash_cpu PRIVATE -Wall -Wextra -Werror -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w125_b_specdepth_kvstash_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w125_b_specdepth_kvstash_cpu COMMAND test_w125_b_specdepth_kvstash_cpu)

        # CPU-only: Wave-135-B same-slot m=1 PCIe KV-gather deduplication.
        # ASan+UBSan: hash collisions/duplicates, fail-closed eligibility, registry,
        # and 64-seed byte-exact PCIe simulation across B=1..4, K=0..3.
        add_executable(test_w135_b_m1_kv_dedup_cpu tests/test_w135_b_m1_kv_dedup_cpu.cpp)
        target_include_directories(test_w135_b_m1_kv_dedup_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_compile_features(test_w135_b_m1_kv_dedup_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w135_b_m1_kv_dedup_cpu PRIVATE -Wall -Wextra -Werror -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w135_b_m1_kv_dedup_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w135_b_m1_kv_dedup_cpu COMMAND test_w135_b_m1_kv_dedup_cpu)
        # CPU-only: Wave-126A N48 Stage-1 router fixes (root_row_mask across all 5 sites, s_ids[256] for M=16),
        # adaptive K=3 (M=16) Batch-MTP (NEFON_B4_MTP_ADAPTIVE_K3), and batched sparse MTP drafting
        # (NEFON_B4_MTP_SPARSE_BATCHED). ASan+UBSan, -Werror -UNDEBUG.
        add_executable(test_w126_a_router_m16_mtp_cpu tests/test_w126_a_router_m16_mtp_cpu.cpp)
        target_include_directories(test_w126_a_router_m16_mtp_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_compile_features(test_w126_a_router_m16_mtp_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w126_a_router_m16_mtp_cpu PRIVATE -Wall -Wextra -Werror -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w126_a_router_m16_mtp_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w126_a_router_m16_mtp_cpu COMMAND test_w126_a_router_m16_mtp_cpu ${CMAKE_CURRENT_SOURCE_DIR})

        add_executable(test_w127_a_ragged_k4_cpu tests/test_w127_a_ragged_k4_cpu.cpp)
        target_include_directories(test_w127_a_ragged_k4_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_compile_features(test_w127_a_ragged_k4_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w127_a_ragged_k4_cpu PRIVATE -Wall -Wextra -Werror -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w127_a_ragged_k4_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w127_a_ragged_k4_cpu COMMAND test_w127_a_ragged_k4_cpu)

        add_executable(test_w126_b_graph_kvstash_box64_cpu tests/test_w126_b_graph_kvstash_box64_cpu.cpp)
        target_include_directories(test_w126_b_graph_kvstash_box64_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_compile_features(test_w126_b_graph_kvstash_box64_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w126_b_graph_kvstash_box64_cpu PRIVATE -Wall -Wextra -Werror -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w126_b_graph_kvstash_box64_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w126_b_graph_kvstash_box64_cpu COMMAND test_w126_b_graph_kvstash_box64_cpu)

        add_executable(test_w126b_allm_kvstash_slimkey_cpu tests/test_w126b_allm_kvstash_slimkey_cpu.cpp)
        target_include_directories(test_w126b_allm_kvstash_slimkey_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_compile_features(test_w126b_allm_kvstash_slimkey_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w126b_allm_kvstash_slimkey_cpu PRIVATE -Wall -Wextra -Werror -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w126b_allm_kvstash_slimkey_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w126b_allm_kvstash_slimkey_cpu COMMAND test_w126b_allm_kvstash_slimkey_cpu)

        add_executable(test_w127_b_mtp512_n48_trace_cpu tests/test_w127_b_mtp512_n48_trace_cpu.cpp)
        target_include_directories(test_w127_b_mtp512_n48_trace_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_compile_features(test_w127_b_mtp512_n48_trace_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w127_b_mtp512_n48_trace_cpu PRIVATE -Wall -Wextra -Werror -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w127_b_mtp512_n48_trace_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w127_b_mtp512_n48_trace_cpu COMMAND test_w127_b_mtp512_n48_trace_cpu)

        add_executable(test_w128_a_pkt_indexer_cpu tests/test_w128_a_pkt_indexer_cpu.cpp)
        target_include_directories(test_w128_a_pkt_indexer_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_compile_features(test_w128_a_pkt_indexer_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w128_a_pkt_indexer_cpu PRIVATE -Wall -Wextra -Werror -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w128_a_pkt_indexer_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w128_a_pkt_indexer_cpu COMMAND test_w128_a_pkt_indexer_cpu)

        add_executable(test_w128_b_pkt_sampler_cpu tests/test_w128_b_pkt_sampler_cpu.cpp)
        target_include_directories(test_w128_b_pkt_sampler_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_compile_features(test_w128_b_pkt_sampler_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w128_b_pkt_sampler_cpu PRIVATE -Wall -Wextra -Werror -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w128_b_pkt_sampler_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w128_b_pkt_sampler_cpu COMMAND test_w128_b_pkt_sampler_cpu)

        add_executable(test_w130_c_pkt_sampler_row_bans_cpu tests/test_w130_c_pkt_sampler_row_bans_cpu.cpp)
        target_include_directories(test_w130_c_pkt_sampler_row_bans_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_compile_features(test_w130_c_pkt_sampler_row_bans_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w130_c_pkt_sampler_row_bans_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w130_c_pkt_sampler_row_bans_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w130_c_pkt_sampler_row_bans_cpu COMMAND test_w130_c_pkt_sampler_row_bans_cpu)
    endif()

    # CPU-only: Wave-140-B NEFON_B4_W100_FUSED_W2_LANES (default OFF) -- W100 hybrid MoE fused cold-W2 lanes:
    # fail-closed launch planner (flag off / empty fast|warm lane / warm lane skipped by W130B dead buckets /
    # > 64 KiB LDS), partitioned-grid CTA mapping == legacy two-launch mapping over random Zipf/router plans
    # (M=2..16, K in {2,4,8,10}, empty fast lane, empty warm lane, full fast+warm, hot experts), d_partials
    # write-disjointness (every float written exactly once, no write race), d_done_counters arrival conservation
    # (sum(my_arr) == (num_cold+num_hot)*k_grid per nb, exactly one is_last, counter returns to 0) over
    # sequential / reverse / shuffled CTA completion orders, 0-ULP bit-identity of partials + fused reduce
    # (ascending-kp FMA order) under both schedules, gfx1100 occupancy model, registry uniqueness + "0" default.
    # ASan+UBSan, -UNDEBUG (asserts on), -Wall -Wextra -Werror -Wpedantic (g++ 15 + clang++ 21).
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64" AND (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang"))
        add_executable(test_w140_b_w100_fused_w2_cpu tests/test_w140_b_w100_fused_w2_cpu.cpp)
        target_include_directories(test_w140_b_w100_fused_w2_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_compile_features(test_w140_b_w100_fused_w2_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w140_b_w100_fused_w2_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w140_b_w100_fused_w2_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w140_b_w100_fused_w2_cpu COMMAND test_w140_b_w100_fused_w2_cpu)
    endif()
    # CPU-only: Wave-142-D NEFON_B4_W100_FUSED_HOT_COLD (default OFF) -- W100 hybrid MoE HOT16+COLD
    # launch/barrier collapse: PILLAR A folds cold W1 (cnt<=6) + hot16 IU8-V_WMMA W1 (7<=cnt<=16) into one
    # 1-D partitioned grid, PILLAR B folds the cold W2 lanes (fast|warm) + the hot16 W2 role into one 2-D
    # partitioned grid (blockIdx.x == nb in every role). Coverage: fail-closed planner matrix (flag off,
    # bad dims, empty/skipped hot lane, dropped cold lanes, > 64 KiB LDS, VGPR budget, spills, dominant-lane
    # occupancy regression), [M] measured gfx1100 ELF resource table (0/0 spills, <=128 VGPR, fused waves/CU
    # == the dominant legacy lane), per-CTA work-multiset dispatch parity over M=1..16 x K in {2,4,8,10} x
    # Zipf/uniform/flat routers (identical work items, nothing duplicated or dropped, disjoint pair sets),
    # d_partials write-disjointness + d_done_counters arrival conservation over sequential/reverse/shuffled
    # completion orders, 0-ULP bit-identity of d_partials and y_out_f32 (arrival-order-independent reduce),
    # {2,15,215} bitwidth invariance, pargroup=0/1 plan byte-identity, 6 -> 3 launches/layer accounting
    # (168 -> 84 per step, -56 vs the W140-B baseline) and registry uniqueness + "0" default.
    # ASan+UBSan, -UNDEBUG (asserts on), -Wall -Wextra -Werror -Wpedantic (g++ 15 + clang++ 21).
    # CPU-only: Wave-143-B NEFON_B4_W100_PERSISTENT_MEGA_MOE (default OFF) -- ONE persistent
    # grouper->BARRIER->W1->BARRIER->W2 kernel per MoE layer (84 -> 28 launches + 28 graph barriers per
    # decode step @ 28 layers; 84 -> 56 when the grouper fold is rejected): gfx1100 co-residency proof
    # from the measured ELF (112 VGPR / 0-0 spills => 2 CTAs/CU => 192 resident CTAs), fail-closed
    # planner matrix, dead-tail barrier placement, the N=100 HIP-graph replay invariant (no hang, no
    # stale generation), work-item parity of the persistent grid vs the legacy grid, 0-ULP oracle and
    # launch/barrier accounting. ASan+UBSan, -UNDEBUG, -Wall -Wextra -Werror -Wpedantic.
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64" AND (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang"))
        add_executable(test_w143_b_persistent_mega_moe_cpu tests/test_w143_b_persistent_mega_moe_cpu.cpp)
        target_include_directories(test_w143_b_persistent_mega_moe_cpu PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/csrc/nemochonk)
        target_compile_features(test_w143_b_persistent_mega_moe_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w143_b_persistent_mega_moe_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w143_b_persistent_mega_moe_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w143_b_persistent_mega_moe_cpu COMMAND test_w143_b_persistent_mega_moe_cpu)
    endif()
    # CPU-only: Wave-144-A (INV-24A Part 2) segB4 9-segment B=4 spill-graph policy + Pro-VII remote
    # split-K M=12 online-LSE merge. Pure-C++ header (zero external deps). Checks: settings_registry
    # uniqueness + Bool/"0", 9-segment boundary state machine (RPC never under capture), Pro7WouldDispatch
    # tolerance in W123/W129A ONLY when seg_pro7_splitk=true, fail-closed on M>12 / pro7_disconnected /
    # b4_pair_compact_.active, bounded LRU cap <= 32 + W140-C full-scope sweep, and online-LSE
    # (O_rem, m_rem, l_rem) FP32 merge parity <= 1e-5 over [-80,+80], empty partitions, M=1..12, cross-
    # checked bit-for-bit against pro7_ipc::merge_local_remote_lse_f32. ASan+UBSan, -UNDEBUG, strict.
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64" AND (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang"))
        add_executable(test_w144_a_pro7_segb4_splitk_cpu tests/test_w144_a_pro7_segb4_splitk_cpu.cpp)
        target_include_directories(test_w144_a_pro7_segb4_splitk_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_compile_features(test_w144_a_pro7_segb4_splitk_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w144_a_pro7_segb4_splitk_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w144_a_pro7_segb4_splitk_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w144_a_pro7_segb4_splitk_cpu COMMAND test_w144_a_pro7_segb4_splitk_cpu)
    endif()
    # CPU-only: Wave-145-A live wiring of W143-E zero-hipGraphExec B=4 AQL-2 + W144-B canonical sorted
    # Elastic-12 keys. Pure-C++ headers (zero external deps). Checks: settings_registry uniqueness + Bool/"0"
    # for NEFON_B4_AQL2_ZERO_EXEC_LIVE / NEFON_B4_ELASTIC12_CANONICAL_SORT; w143e plan admission is strict
    # fail-closed (0 nodes / Memset / Memcpy / unknown kernel / unpacked kernarg / invalid plan all reject) and
    # should_skip_instantiate matches evaluate_b4_build_decision for every retention mode; the zero-exec slot
    # state machine (live with exec==null, NotSubmitted -> FallbackEager, SubmittedUnknown -> poison, never
    # FallbackHipGraphExec without an exec); w142a canonical_sort_gate refuses every k[b]-baking path and admits
    # only the packet-driven ones; CanonicalKeyTracker exact distinct count over all 66 / 355 tuples; fairness
    # floor keeps rows<=M, lifts only drafting slots, recomputes redistributed; and a static source audit of
    # nemochonk_engine.cu (no cudaGraphLaunch(nullptr) reachable: null-exec guard + eager signal present,
    # BatchGraphEntry::is_live used for lookup/pick/heal, instantiate is skipped only after a built session).
    # ASan+UBSan, -UNDEBUG, strict.
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64" AND (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang"))
        add_executable(test_w145_a_aql2_zeroexec_and_sorted_e12_cpu tests/test_w145_a_aql2_zeroexec_and_sorted_e12_cpu.cpp)
        target_include_directories(test_w145_a_aql2_zeroexec_and_sorted_e12_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_compile_features(test_w145_a_aql2_zeroexec_and_sorted_e12_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w145_a_aql2_zeroexec_and_sorted_e12_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w145_a_aql2_zeroexec_and_sorted_e12_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w145_a_aql2_zeroexec_and_sorted_e12_cpu COMMAND test_w145_a_aql2_zeroexec_and_sorted_e12_cpu ${CMAKE_CURRENT_SOURCE_DIR})
    endif()
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64" AND (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang"))
        add_executable(test_w142_d_w100_moe_fusion_cpu tests/test_w142_d_w100_moe_fusion_cpu.cpp)
        target_include_directories(test_w142_d_w100_moe_fusion_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_compile_features(test_w142_d_w100_moe_fusion_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w142_d_w100_moe_fusion_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w142_d_w100_moe_fusion_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w142_d_w100_moe_fusion_cpu COMMAND test_w142_d_w100_moe_fusion_cpu)
    endif()
    # CPU-only: Wave-125-A NEFON_B4_VRAM_BOX64_INDEX (default OFF) -- 17 MiB Box64 in XTX VRAM for the
    # spilled B=4 DSA indexer: budget math (8 x 4 x 4,096 x 136 B = 17,825,792 B <= 17.00 MiB), 0-FN
    # mathematical invariant of the outward ExactF32 Box64 bound + pigeonhole tau across random /
    # clustered / adversarial INT4 key distributions (bit-identical Top-K vs brute force at 8K, 68K,
    # 262K), partial tail always kept, watermark invalidation / rebuild (W122 restore, truncation,
    # rollback), overflow / <15 % / too-long fail-closed fallback, registry uniqueness + OFF default,
    # and a static graph-safety audit (no sync / memcpy / malloc in the pruned path). ASan+UBSan, -UNDEBUG.
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64" AND (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang"))
        add_executable(test_w125_a_vram_box64_b4_cpu tests/test_w125_a_vram_box64_b4_cpu.cpp)
        target_include_directories(test_w125_a_vram_box64_b4_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_compile_features(test_w125_a_vram_box64_b4_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w125_a_vram_box64_b4_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w125_a_vram_box64_b4_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w125_a_vram_box64_b4_cpu COMMAND test_w125_a_vram_box64_b4_cpu ${CMAKE_CURRENT_SOURCE_DIR})
    endif()

    # CPU-only: Wave-120 Track C legacy solo re-arm hook vs W49A batch-slot prefill (cohort tier/stride
    # simulation, real w110c/w111 admission rules) + 5L Repo-KV Slab HTTP wiring (gate, 405, KILL-1/3,
    # round trip, /health summary). ASan+UBSan, -Werror.
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64" AND (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang"))
        add_executable(test_w124_a1_b4_prefill_turbo_cpu tests/test_w124_a1_b4_prefill_turbo_cpu.cpp)
        target_include_directories(test_w124_a1_b4_prefill_turbo_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_compile_features(test_w124_a1_b4_prefill_turbo_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w124_a1_b4_prefill_turbo_cpu PRIVATE -Wall -Wextra -Werror -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w124_a1_b4_prefill_turbo_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w124_a1_b4_prefill_turbo_cpu COMMAND test_w124_a1_b4_prefill_turbo_cpu)

        add_executable(test_w126_c_prefill_rocket_cpu tests/test_w126_c_prefill_rocket_cpu.cpp)
        target_include_directories(test_w126_c_prefill_rocket_cpu PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
        target_compile_features(test_w126_c_prefill_rocket_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w126_c_prefill_rocket_cpu PRIVATE -Wall -Wextra -Werror -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w126_c_prefill_rocket_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w126_c_prefill_rocket_cpu COMMAND test_w126_c_prefill_rocket_cpu)

        add_executable(test_w129_a_vram_idx_and_mtp_tau_cpu tests/test_w129_a_vram_idx_and_mtp_tau_cpu.cpp)
        target_include_directories(test_w129_a_vram_idx_and_mtp_tau_cpu PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/pro7_sidecar
            ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
        target_compile_features(test_w129_a_vram_idx_and_mtp_tau_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w129_a_vram_idx_and_mtp_tau_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w129_a_vram_idx_and_mtp_tau_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w129_a_vram_idx_and_mtp_tau_cpu COMMAND test_w129_a_vram_idx_and_mtp_tau_cpu)

        add_executable(test_w130_d_vram_idx_split_tail_cpu tests/test_w130_d_vram_idx_split_tail_cpu.cpp)
        target_include_directories(test_w130_d_vram_idx_split_tail_cpu PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/pro7_sidecar
            ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
        target_compile_features(test_w130_d_vram_idx_split_tail_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w130_d_vram_idx_split_tail_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w130_d_vram_idx_split_tail_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w130_d_vram_idx_split_tail_cpu COMMAND test_w130_d_vram_idx_split_tail_cpu)

        add_executable(test_w132_a_per_row_lora_and_hits_cpu tests/test_w132_a_per_row_lora_and_hits_cpu.cpp)
        target_include_directories(test_w132_a_per_row_lora_and_hits_cpu PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
        target_compile_features(test_w132_a_per_row_lora_and_hits_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w132_a_per_row_lora_and_hits_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w132_a_per_row_lora_and_hits_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w132_a_per_row_lora_and_hits_cpu COMMAND test_w132_a_per_row_lora_and_hits_cpu)

        add_executable(test_w133_e_graph_vram_collapse_cpu tests/test_w133_e_graph_vram_collapse_cpu.cpp)
        target_include_directories(test_w133_e_graph_vram_collapse_cpu PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
        target_compile_features(test_w133_e_graph_vram_collapse_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w133_e_graph_vram_collapse_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w133_e_graph_vram_collapse_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w133_e_graph_vram_collapse_cpu COMMAND test_w133_e_graph_vram_collapse_cpu)

        # Wave-138-F: 24h+ Zero-VRAM-Drift Self-Healing (NEFON_B4_GRAPH_MEM_TRIM_INTERVAL /
        # NEFON_B4_GRAPH_RESET_MIN_FREE_MIB, default OFF). Pure C++20 policy controller. 0% GPU.
        add_executable(test_w138_f_graph_mem_healer_cpu tests/test_w138_f_graph_mem_healer_cpu.cpp)
        target_include_directories(test_w138_f_graph_mem_healer_cpu PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
        target_compile_features(test_w138_f_graph_mem_healer_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w138_f_graph_mem_healer_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w138_f_graph_mem_healer_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w138_f_graph_mem_healer_cpu COMMAND test_w138_f_graph_mem_healer_cpu)
        # Wave-138-C: per-field b4_spill_graph key churn histogram + safe pkt-collapse (NEFON_B4_VERIFY_KEY_PKT_COLLAPSE, default OFF). Pure C++20, 0% GPU.
        add_executable(test_w138_c_graph_key_collapse_cpu tests/test_w138_c_graph_key_collapse_cpu.cpp)
        target_include_directories(test_w138_c_graph_key_collapse_cpu PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
        target_compile_features(test_w138_c_graph_key_collapse_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w138_c_graph_key_collapse_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w138_c_graph_key_collapse_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w138_c_graph_key_collapse_cpu COMMAND test_w138_c_graph_key_collapse_cpu)

        # Wave-139-D: W138-F trim-85%/<0.5% overhead + B=4 6.2 GB/s PCIe x4 roofline + spot Young/Daly
        # fault-tree gate (CONTRACT_19). Pure C++20 foundation (default OFF). 0% GPU.
        add_executable(test_w139_d_trim85_roofline_gate_cpu tests/test_w139_d_trim85_roofline_gate_cpu.cpp)
        target_include_directories(test_w139_d_trim85_roofline_gate_cpu PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
        target_compile_features(test_w139_d_trim85_roofline_gate_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w139_d_trim85_roofline_gate_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w139_d_trim85_roofline_gate_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w139_d_trim85_roofline_gate_cpu COMMAND test_w139_d_trim85_roofline_gate_cpu)
        set_tests_properties(test_w139_d_trim85_roofline_gate_cpu PROPERTIES
            WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..
            ENVIRONMENT "W139D_REPO_ROOT=${CMAKE_CURRENT_SOURCE_DIR}/..")

        # Wave-134-C: Zero-Sync draft->verify device packet (NEFON_B4_ZERO_SYNC_DRAFT_VERIFY, default OFF). Pure C++20
        # shared logic (eligibility matrix, packet packing bit-exactness, TVD=0 accept parity, registry). 0% GPU.
        add_executable(test_w134_c_zero_sync_draft_verify_cpu tests/test_w134_c_zero_sync_draft_verify_cpu.cpp)
        target_include_directories(test_w134_c_zero_sync_draft_verify_cpu PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
        target_compile_features(test_w134_c_zero_sync_draft_verify_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w134_c_zero_sync_draft_verify_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w134_c_zero_sync_draft_verify_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w134_c_zero_sync_draft_verify_cpu COMMAND test_w134_c_zero_sync_draft_verify_cpu)

        # Wave-134-E: 3-Way Zero-VRAM Draft Fusion (SpecSplice -> CPU SymbolTrie -> FastMTP, M <= 12) +
        # DSA DeadSpan mask + Calibrated DSA adaptive-K CPU regression (header-only, 0 external deps, 0% GPU).
        add_executable(test_w134_e_threeway_draft_fusion_cpu tests/test_w134_e_threeway_draft_fusion_cpu.cpp)
        target_include_directories(test_w134_e_threeway_draft_fusion_cpu PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
        target_compile_features(test_w134_e_threeway_draft_fusion_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w134_e_threeway_draft_fusion_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w134_e_threeway_draft_fusion_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w134_e_threeway_draft_fusion_cpu COMMAND test_w134_e_threeway_draft_fusion_cpu)

        # Wave-135-D: W134-E live A/B fix (SymbolTrie min_depth/min_count/min_conf + MTP high-conf skip
        # + per-slot EMA backoff) CPU regression + synthetic benchmark (header-only, 0% GPU).
        add_executable(test_w135_d_threeway_precision_cpu tests/test_w135_d_threeway_precision_cpu.cpp)
        target_include_directories(test_w135_d_threeway_precision_cpu PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
        target_compile_features(test_w135_d_threeway_precision_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w135_d_threeway_precision_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w135_d_threeway_precision_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w135_d_threeway_precision_cpu COMMAND test_w135_d_threeway_precision_cpu)

        # Wave-134-B (CONTRACT_09): JCGA-EXL3 dual-guarded verifier + B4-ZeroWeight-Think branch controller.
        add_executable(test_w134_b_jcga_and_b4_think_cpu tests/test_w134_b_jcga_and_b4_think_cpu.cpp)
        target_include_directories(test_w134_b_jcga_and_b4_think_cpu PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
        target_compile_features(test_w134_b_jcga_and_b4_think_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w134_b_jcga_and_b4_think_cpu PRIVATE -Wall -Wextra -Wpedantic -Werror -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w134_b_jcga_and_b4_think_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w134_b_jcga_and_b4_think_cpu COMMAND test_w134_b_jcga_and_b4_think_cpu)

        add_executable(test_w132_b_b4_specsplice_k4_cpu tests/test_w132_b_b4_specsplice_k4_cpu.cpp)
        target_include_directories(test_w132_b_b4_specsplice_k4_cpu PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
        if(NEFON_USE_HIP)
            target_include_directories(test_w132_b_b4_specsplice_k4_cpu BEFORE PRIVATE ${NEFON_HIP_COMPAT_DIR})
            target_compile_definitions(test_w132_b_b4_specsplice_k4_cpu PRIVATE NEFON_USE_HIP=1 __HIP_PLATFORM_AMD__=1)
            target_link_libraries(test_w132_b_b4_specsplice_k4_cpu PRIVATE hip::host Threads::Threads)
        else()
            target_link_libraries(test_w132_b_b4_specsplice_k4_cpu PRIVATE CUDA::cudart Threads::Threads)
        endif()
        target_compile_features(test_w132_b_b4_specsplice_k4_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w132_b_b4_specsplice_k4_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w132_b_b4_specsplice_k4_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w132_b_b4_specsplice_k4_cpu COMMAND test_w132_b_b4_specsplice_k4_cpu)

        add_executable(test_w134_a_b4_specsplice_turbo_cpu tests/test_w134_a_b4_specsplice_turbo_cpu.cpp)
        target_include_directories(test_w134_a_b4_specsplice_turbo_cpu PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
        if(NEFON_USE_HIP)
            target_include_directories(test_w134_a_b4_specsplice_turbo_cpu BEFORE PRIVATE ${NEFON_HIP_COMPAT_DIR})
            target_compile_definitions(test_w134_a_b4_specsplice_turbo_cpu PRIVATE NEFON_USE_HIP=1 __HIP_PLATFORM_AMD__=1)
            target_link_libraries(test_w134_a_b4_specsplice_turbo_cpu PRIVATE hip::host Threads::Threads)
        else()
            target_link_libraries(test_w134_a_b4_specsplice_turbo_cpu PRIVATE CUDA::cudart Threads::Threads)
        endif()
        target_compile_features(test_w134_a_b4_specsplice_turbo_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w134_a_b4_specsplice_turbo_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w134_a_b4_specsplice_turbo_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w134_a_b4_specsplice_turbo_cpu COMMAND test_w134_a_b4_specsplice_turbo_cpu)
        add_test(NAME test_w132_b_runner_off COMMAND test_w86_b4_batch_turbo_cpu off)
        set_tests_properties(test_w132_b_runner_off PROPERTIES ENVIRONMENT "NEFON_B4_SPECSPLICE_K4=0")
        add_test(NAME test_w132_b_runner_on COMMAND test_w86_b4_batch_turbo_cpu on)
        set_tests_properties(test_w132_b_runner_on PROPERTIES ENVIRONMENT "NEFON_B4_SPECSPLICE_K4=1")

        add_executable(test_w133_d_pca16_lmhead_selfcost_cpu tests/test_w133_d_pca16_lmhead_selfcost_cpu.cpp)
        target_include_directories(test_w133_d_pca16_lmhead_selfcost_cpu PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
        if(NEFON_USE_HIP)
            target_include_directories(test_w133_d_pca16_lmhead_selfcost_cpu BEFORE PRIVATE ${NEFON_HIP_COMPAT_DIR})
            target_compile_definitions(test_w133_d_pca16_lmhead_selfcost_cpu PRIVATE NEFON_USE_HIP=1 __HIP_PLATFORM_AMD__=1)
        endif()
        target_compile_features(test_w133_d_pca16_lmhead_selfcost_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w133_d_pca16_lmhead_selfcost_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w133_d_pca16_lmhead_selfcost_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w133_d_pca16_lmhead_selfcost_cpu COMMAND test_w133_d_pca16_lmhead_selfcost_cpu)

        add_executable(test_w138_d_v4_micro_collapse_cpu tests/test_w138_d_v4_micro_collapse_cpu.cpp)
        target_include_directories(test_w138_d_v4_micro_collapse_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_compile_features(test_w138_d_v4_micro_collapse_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w138_d_v4_micro_collapse_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w138_d_v4_micro_collapse_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w138_d_v4_micro_collapse_cpu COMMAND test_w138_d_v4_micro_collapse_cpu)

        add_executable(test_w134_d_v4_lockin_selfcost_cpu tests/test_w134_d_v4_lockin_selfcost_cpu.cpp)
        target_include_directories(test_w134_d_v4_lockin_selfcost_cpu PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
        if(NEFON_USE_HIP)
            target_include_directories(test_w134_d_v4_lockin_selfcost_cpu BEFORE PRIVATE ${NEFON_HIP_COMPAT_DIR})
            target_compile_definitions(test_w134_d_v4_lockin_selfcost_cpu PRIVATE NEFON_USE_HIP=1 __HIP_PLATFORM_AMD__=1)
        endif()
        target_compile_features(test_w134_d_v4_lockin_selfcost_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w134_d_v4_lockin_selfcost_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w134_d_v4_lockin_selfcost_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w134_d_v4_lockin_selfcost_cpu COMMAND test_w134_d_v4_lockin_selfcost_cpu)

        add_executable(test_w135_a_moe_hotperm_cpu tests/test_w135_a_moe_hotperm_cpu.cpp)
        target_include_directories(test_w135_a_moe_hotperm_cpu PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
        target_compile_features(test_w135_a_moe_hotperm_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w135_a_moe_hotperm_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w135_a_moe_hotperm_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w135_a_moe_hotperm_cpu COMMAND test_w135_a_moe_hotperm_cpu)

        # Wave-135-C: Full-Live Zero-Sync (NEFON_B4_ZERO_SYNC_LIVE_PHASE_SPLICE) -- on-device decensor think-state /
        # per-row LoRA phase + row_tables / SpecSplice merge parity vs the legacy host loops, post-Verify-sync host
        # state replay (10k transitions), splice budget merge, graph-key determinism matrix, registry. 0% GPU.
        add_executable(test_w135_c_zero_sync_live_phase_cpu tests/test_w135_c_zero_sync_live_phase_cpu.cpp)
        target_include_directories(test_w135_c_zero_sync_live_phase_cpu PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
        target_compile_features(test_w135_c_zero_sync_live_phase_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w135_c_zero_sync_live_phase_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w135_c_zero_sync_live_phase_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w135_c_zero_sync_live_phase_cpu COMMAND test_w135_c_zero_sync_live_phase_cpu)

        # Wave-136-E: Live Zero-Sync LoraBatchActive Case-A unlock + reject-reason histogram.
        # Proves root-row-guaranteed-active is bit-identical to legacy lora_batch_active_ (20k random
        # homogeneous AnswerOnly/ThinkOnly states, 0 mismatches) and that reject histogram counts every
        # ineligible reason accurately. 0% GPU.
        add_executable(test_w136_e_zero_sync_unlock_cpu tests/test_w136_e_zero_sync_unlock_cpu.cpp)
        target_include_directories(test_w136_e_zero_sync_unlock_cpu PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
        target_compile_features(test_w136_e_zero_sync_unlock_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w136_e_zero_sync_unlock_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w136_e_zero_sync_unlock_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w136_e_zero_sync_unlock_cpu COMMAND test_w136_e_zero_sync_unlock_cpu)

        # Wave-137-D: 99.9% Live Zero-Sync (phase-barrier + ragged want_k, 100% TVD=0).
        add_executable(test_w137_d_zero_sync_99pct_cpu tests/test_w137_d_zero_sync_99pct_cpu.cpp)
        target_include_directories(test_w137_d_zero_sync_99pct_cpu PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
        target_compile_features(test_w137_d_zero_sync_99pct_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w137_d_zero_sync_99pct_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w137_d_zero_sync_99pct_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w137_d_zero_sync_99pct_cpu COMMAND test_w137_d_zero_sync_99pct_cpu)

        # Wave-143-A: CCD0 V-Cache async grammar/suffix/cross-slot drafter + certified K=0 MTP.
        add_executable(test_w143_a_vcache_grammar_drafter_cpu tests/test_w143_a_vcache_grammar_drafter_cpu.cpp)
        target_include_directories(test_w143_a_vcache_grammar_drafter_cpu PRIVATE include third_party)
        target_compile_features(test_w143_a_vcache_grammar_drafter_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w143_a_vcache_grammar_drafter_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w143_a_vcache_grammar_drafter_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w143_a_vcache_grammar_drafter_cpu COMMAND test_w143_a_vcache_grammar_drafter_cpu)

        # Wave-144-B: N91-Inv30B domain/runlen K=0 gate + N92-H9B acceptance-gated hybrid fill +
        # N94-H23B canonical sorted Elastic-12 keys (exact 355->39 / 66->11 cardinality).
        add_executable(test_w144_b_k0_domain_and_sorted_e12_cpu tests/test_w144_b_k0_domain_and_sorted_e12_cpu.cpp)
        target_include_directories(test_w144_b_k0_domain_and_sorted_e12_cpu PRIVATE include third_party)
        target_compile_features(test_w144_b_k0_domain_and_sorted_e12_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w144_b_k0_domain_and_sorted_e12_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w144_b_k0_domain_and_sorted_e12_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w144_b_k0_domain_and_sorted_e12_cpu COMMAND test_w144_b_k0_domain_and_sorted_e12_cpu)

        add_executable(test_w142_a_elastic12_draft_cpu tests/test_w142_a_elastic12_draft_cpu.cpp)
        target_include_directories(test_w142_a_elastic12_draft_cpu PRIVATE include third_party)
        target_compile_features(test_w142_a_elastic12_draft_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w142_a_elastic12_draft_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w142_a_elastic12_draft_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w142_a_elastic12_draft_cpu COMMAND test_w142_a_elastic12_draft_cpu)

        # Wave-143-C: Elastic-12 isolated-slot capacity + Pro-VII V4 B4HardRows compaction unlock +
        # W136-C full-occupancy d_early_stop contract (0% GPU, ASan+UBSan, -Werror -Wpedantic).
        add_executable(test_w143_c_elastic12_v4compact_gdp_cpu tests/test_w143_c_elastic12_v4compact_gdp_cpu.cpp)
        target_include_directories(test_w143_c_elastic12_v4compact_gdp_cpu PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
        target_compile_features(test_w143_c_elastic12_v4compact_gdp_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w143_c_elastic12_v4compact_gdp_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic -UNDEBUG
            -ffp-contract=off -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w143_c_elastic12_v4compact_gdp_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w143_c_elastic12_v4compact_gdp_cpu COMMAND test_w143_c_elastic12_v4compact_gdp_cpu)

        # Wave-136-B: B4 MTP Draft Turbo (conf-stop pass-2 skip + SpecSplice/EMA full-skip, 100% TVD=0).
        add_executable(test_w136_b_mtp_turbo_cpu tests/test_w136_b_mtp_turbo_cpu.cpp)
        target_include_directories(test_w136_b_mtp_turbo_cpu PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
        target_compile_features(test_w136_b_mtp_turbo_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w136_b_mtp_turbo_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w136_b_mtp_turbo_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w136_b_mtp_turbo_cpu COMMAND test_w136_b_mtp_turbo_cpu)

        # Wave-136-C: B=4 GDP-32L Launch Collapse audit + M=9..16 decay/beta 144-CTA fullocc (0-ULP).
        add_executable(test_w136_c_gdp_launch_collapse_cpu tests/test_w136_c_gdp_launch_collapse_cpu.cpp)
        target_include_directories(test_w136_c_gdp_launch_collapse_cpu PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
        target_compile_features(test_w136_c_gdp_launch_collapse_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w136_c_gdp_launch_collapse_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic -UNDEBUG
            -ffp-contract=off -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w136_c_gdp_launch_collapse_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w136_c_gdp_launch_collapse_cpu COMMAND test_w136_c_gdp_launch_collapse_cpu)

        add_executable(test_w138_a_mtp_v4_occupancy_cpu tests/test_w138_a_mtp_v4_occupancy_cpu.cpp)
        target_include_directories(test_w138_a_mtp_v4_occupancy_cpu PRIVATE include third_party)
        target_compile_features(test_w138_a_mtp_v4_occupancy_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w138_a_mtp_v4_occupancy_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic -UNDEBUG
            -ffp-contract=off -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w138_a_mtp_v4_occupancy_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w138_a_mtp_v4_occupancy_cpu COMMAND test_w138_a_mtp_v4_occupancy_cpu)

        # Wave-137-B: Device-Side 3-Way Draft Fusion (SpecSplice + SymbolTrie + FastMTP)
        # inside Zero-Sync (NEFON_B4_ZERO_SYNC_TRIE_FUSION). CPU-only parity: 20k trials
        # vs legacy W134-E/W135-D cascade (SpecSplice>Trie[mtp_prob_max gate]>FastMTP),
        # NaN/Inf p0 fail-closed, phase-barrier on trie tokens, registry uniqueness. 0% GPU.
        add_executable(test_w137_b_zero_sync_trie_fusion_cpu tests/test_w137_b_zero_sync_trie_fusion_cpu.cpp)
        target_include_directories(test_w137_b_zero_sync_trie_fusion_cpu PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
        target_compile_features(test_w137_b_zero_sync_trie_fusion_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w137_b_zero_sync_trie_fusion_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w137_b_zero_sync_trie_fusion_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w137_b_zero_sync_trie_fusion_cpu COMMAND test_w137_b_zero_sync_trie_fusion_cpu)

        add_executable(test_w137_e_confstop_and_coalesce_cpu tests/test_w137_e_confstop_and_coalesce_cpu.cpp)
        target_include_directories(test_w137_e_confstop_and_coalesce_cpu PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
        target_compile_features(test_w137_e_confstop_and_coalesce_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w137_e_confstop_and_coalesce_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w137_e_confstop_and_coalesce_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w137_e_confstop_and_coalesce_cpu COMMAND test_w137_e_confstop_and_coalesce_cpu)

        add_executable(test_w131_b_graphcap_solo_starvation_cpu
            tests/test_w131_b_graphcap_solo_starvation_cpu.cpp)
        target_include_directories(test_w131_b_graphcap_solo_starvation_cpu PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
        if(NEFON_USE_HIP)
            target_include_directories(test_w131_b_graphcap_solo_starvation_cpu BEFORE PRIVATE ${NEFON_HIP_COMPAT_DIR})
            target_compile_definitions(test_w131_b_graphcap_solo_starvation_cpu PRIVATE NEFON_USE_HIP=1 __HIP_PLATFORM_AMD__=1)
            target_link_libraries(test_w131_b_graphcap_solo_starvation_cpu PRIVATE hip::host Threads::Threads)
        else()
            target_link_libraries(test_w131_b_graphcap_solo_starvation_cpu PRIVATE CUDA::cudart Threads::Threads)
        endif()
        target_compile_features(test_w131_b_graphcap_solo_starvation_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w131_b_graphcap_solo_starvation_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w131_b_graphcap_solo_starvation_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w131_b_graphcap_solo_starvation_cpu
            COMMAND test_w131_b_graphcap_solo_starvation_cpu)

        add_executable(test_w125_c_sb_decensor_graph_churn_cpu tests/test_w125_c_sb_decensor_graph_churn_cpu.cpp)
        target_include_directories(test_w125_c_sb_decensor_graph_churn_cpu PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/pro7_sidecar
            ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
        target_compile_features(test_w125_c_sb_decensor_graph_churn_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w125_c_sb_decensor_graph_churn_cpu PRIVATE -Wall -Wextra -Werror -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w125_c_sb_decensor_graph_churn_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w125_c_sb_decensor_graph_churn_cpu COMMAND test_w125_c_sb_decensor_graph_churn_cpu)

        add_executable(test_w130_a_dense_gdp_lmhead_cpu tests/test_w130_a_dense_gdp_lmhead_cpu.cpp)
        target_include_directories(test_w130_a_dense_gdp_lmhead_cpu PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/pro7_sidecar
            ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
        target_compile_features(test_w130_a_dense_gdp_lmhead_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w130_a_dense_gdp_lmhead_cpu PRIVATE -Wall -Wextra -Wpedantic -Werror -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w130_a_dense_gdp_lmhead_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w130_a_dense_gdp_lmhead_cpu COMMAND test_w130_a_dense_gdp_lmhead_cpu)

        add_executable(test_w133_a_w86_multi_m12_cpu tests/test_w133_a_w86_multi_m12_cpu.cpp)
        target_include_directories(test_w133_a_w86_multi_m12_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_compile_features(test_w133_a_w86_multi_m12_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w133_a_w86_multi_m12_cpu PRIVATE -Wall -Wextra -Wpedantic -Werror -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w133_a_w86_multi_m12_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w133_a_w86_multi_m12_cpu COMMAND test_w133_a_w86_multi_m12_cpu)

        add_executable(test_w137_c_exl3_single_m12_cpu tests/test_w137_c_exl3_single_m12_cpu.cpp)
        target_include_directories(test_w137_c_exl3_single_m12_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_compile_features(test_w137_c_exl3_single_m12_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w137_c_exl3_single_m12_cpu PRIVATE -Wall -Wextra -Wpedantic -Werror -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w137_c_exl3_single_m12_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w137_c_exl3_single_m12_cpu COMMAND test_w137_c_exl3_single_m12_cpu)

        add_executable(test_w139_a_exl3_m12_residual_cpu tests/test_w139_a_exl3_m12_residual_cpu.cpp)
        target_include_directories(test_w139_a_exl3_m12_residual_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_compile_features(test_w139_a_exl3_m12_residual_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w139_a_exl3_m12_residual_cpu PRIVATE -Wall -Wextra -Wpedantic -Werror -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w139_a_exl3_m12_residual_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w139_a_exl3_m12_residual_cpu COMMAND test_w139_a_exl3_m12_residual_cpu)

        add_executable(test_w140_d_exl3_fused_expand_cpu tests/test_w140_d_exl3_fused_expand_cpu.cpp)
        target_include_directories(test_w140_d_exl3_fused_expand_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_compile_features(test_w140_d_exl3_fused_expand_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w140_d_exl3_fused_expand_cpu PRIVATE -Wall -Wextra -Wpedantic -Werror -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w140_d_exl3_fused_expand_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w140_d_exl3_fused_expand_cpu COMMAND test_w140_d_exl3_fused_expand_cpu)

        add_executable(test_w141_e_m12_tail_and_routed_up_cpu tests/test_w141_e_m12_tail_and_routed_up_cpu.cpp)
        target_include_directories(test_w141_e_m12_tail_and_routed_up_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_compile_features(test_w141_e_m12_tail_and_routed_up_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w141_e_m12_tail_and_routed_up_cpu PRIVATE -Wall -Wextra -Wpedantic -Werror -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w141_e_m12_tail_and_routed_up_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w141_e_m12_tail_and_routed_up_cpu COMMAND test_w141_e_m12_tail_and_routed_up_cpu)

        add_executable(test_w142_e_exl3_mixed_and_noplan_cpu tests/test_w142_e_exl3_mixed_and_noplan_cpu.cpp)
        target_include_directories(test_w142_e_exl3_mixed_and_noplan_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_compile_features(test_w142_e_exl3_mixed_and_noplan_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w142_e_exl3_mixed_and_noplan_cpu PRIVATE -Wall -Wextra -Wpedantic -Werror -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w142_e_exl3_mixed_and_noplan_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w142_e_exl3_mixed_and_noplan_cpu COMMAND test_w142_e_exl3_mixed_and_noplan_cpu)

        add_executable(test_w143_f_exl3_m16_fused_cpu tests/test_w143_f_exl3_m16_fused_cpu.cpp)
        target_include_directories(test_w143_f_exl3_m16_fused_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_compile_features(test_w143_f_exl3_m16_fused_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w143_f_exl3_m16_fused_cpu PRIVATE -Wall -Wextra -Wpedantic -Werror -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w143_f_exl3_m16_fused_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w143_f_exl3_m16_fused_cpu COMMAND test_w143_f_exl3_m16_fused_cpu)

        # Wave-144-E (N95-H30B / N95-H30C): CCD0 V-Cache EPOCH_TAGGED_RCU shared repo suffix-trie
        # + Context-Adaptive Smooth NoPE-DSA n_ret(L)/W_loc(L) + PIN_RESCUE_FOLD (0% GPU, header-only).
        add_executable(test_w144_e_rcu_vcache_trie_and_dyn_nret_cpu
            tests/test_w144_e_rcu_vcache_trie_and_dyn_nret_cpu.cpp)
        target_include_directories(test_w144_e_rcu_vcache_trie_and_dyn_nret_cpu PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_compile_features(test_w144_e_rcu_vcache_trie_and_dyn_nret_cpu PRIVATE cxx_std_20)
        target_link_libraries(test_w144_e_rcu_vcache_trie_and_dyn_nret_cpu PRIVATE Threads::Threads)
        target_compile_options(test_w144_e_rcu_vcache_trie_and_dyn_nret_cpu PRIVATE
            -Wall -Wextra -Werror -Wpedantic -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w144_e_rcu_vcache_trie_and_dyn_nret_cpu PRIVATE
            -fsanitize=address,undefined)
        add_test(NAME test_w144_e_rcu_vcache_trie_and_dyn_nret_cpu
            COMMAND test_w144_e_rcu_vcache_trie_and_dyn_nret_cpu)

        # WAVE-145-B (N96-H41A / INV-H30B): Guarded CoW-under-interleave 4-state FSM (256-tok
        # blocks) + CCD0 48 MiB EPOCH_TAGGED_RCU shared repo suffix-trie live server wiring +
        # pre-MTP zero-sync hybrid/RCU override (0% GPU, ASan+UBSan, -Wall -Wextra -Werror).
        add_executable(test_w145_b_cow_fsm_and_rcu_trie_live_cpu
            tests/test_w145_b_cow_fsm_and_rcu_trie_live_cpu.cpp)
        target_include_directories(test_w145_b_cow_fsm_and_rcu_trie_live_cpu PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
        if(NEFON_USE_HIP)
            target_include_directories(test_w145_b_cow_fsm_and_rcu_trie_live_cpu BEFORE PRIVATE ${NEFON_HIP_COMPAT_DIR})
            target_compile_definitions(test_w145_b_cow_fsm_and_rcu_trie_live_cpu PRIVATE NEFON_USE_HIP=1 __HIP_PLATFORM_AMD__=1)
            target_link_libraries(test_w145_b_cow_fsm_and_rcu_trie_live_cpu PRIVATE hip::host Threads::Threads)
        else()
            target_link_libraries(test_w145_b_cow_fsm_and_rcu_trie_live_cpu PRIVATE CUDA::cudart Threads::Threads)
        endif()
        target_compile_features(test_w145_b_cow_fsm_and_rcu_trie_live_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w145_b_cow_fsm_and_rcu_trie_live_cpu PRIVATE -Wall -Wextra -Werror -Wno-pedantic -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w145_b_cow_fsm_and_rcu_trie_live_cpu PRIVATE -fsanitize=address,undefined)
        add_test(NAME test_w145_b_cow_fsm_and_rcu_trie_live_cpu
            COMMAND test_w145_b_cow_fsm_and_rcu_trie_live_cpu)

        # WAVE-146-C (N98-H70A / N101-H96C / N96-H37B): Global Cold-Expert Selector (13-Wave
        # 7.516B-hit verification) + 2 MiB Hugepage RcuTrieSlab RAII + 64 B Mixed-LoRA INT8_PER_RANK
        # table & gfx1100 slc=1/glc=0/dlc=0 CPOL contract (0% GPU, ASan+UBSan, -Wall -Wextra -Werror).
        add_executable(test_w146_c_global_cold_huge_rcu_l2_lora_cpu
            tests/test_w146_c_global_cold_huge_rcu_l2_lora_cpu.cpp)
        target_include_directories(test_w146_c_global_cold_huge_rcu_l2_lora_cpu PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_compile_features(test_w146_c_global_cold_huge_rcu_l2_lora_cpu PRIVATE cxx_std_20)
        target_link_libraries(test_w146_c_global_cold_huge_rcu_l2_lora_cpu PRIVATE Threads::Threads)
        target_compile_options(test_w146_c_global_cold_huge_rcu_l2_lora_cpu PRIVATE
            -Wall -Wextra -Werror -Wpedantic -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w146_c_global_cold_huge_rcu_l2_lora_cpu PRIVATE
            -fsanitize=address,undefined)
        add_test(NAME test_w146_c_global_cold_huge_rcu_l2_lora_cpu
            COMMAND test_w146_c_global_cold_huge_rcu_l2_lora_cpu)

        add_executable(test_w122_p0_b4_slot_prefix_cache_cpu
            tests/test_w122_p0_b4_slot_prefix_cache_cpu.cpp csrc/runtime/prefix_disk_spill.cpp)
        target_include_directories(test_w122_p0_b4_slot_prefix_cache_cpu PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
        target_compile_features(test_w122_p0_b4_slot_prefix_cache_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w122_p0_b4_slot_prefix_cache_cpu PRIVATE -Wall -Wextra -Werror -UNDEBUG
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w122_p0_b4_slot_prefix_cache_cpu PRIVATE -fsanitize=address,undefined)
        target_link_libraries(test_w122_p0_b4_slot_prefix_cache_cpu PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
        add_test(NAME test_w122_p0_b4_slot_prefix_cache_cpu COMMAND test_w122_p0_b4_slot_prefix_cache_cpu)

        add_executable(test_w120_c_slot0_and_5l_http_cpu tests/test_w120_c_slot0_and_5l_http_cpu.cpp)
        target_include_directories(test_w120_c_slot0_and_5l_http_cpu PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/pro7_sidecar
            ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
        target_compile_features(test_w120_c_slot0_and_5l_http_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w120_c_slot0_and_5l_http_cpu PRIVATE -Wall -Wextra -Werror
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w120_c_slot0_and_5l_http_cpu PRIVATE -fsanitize=address,undefined)
        target_link_libraries(test_w120_c_slot0_and_5l_http_cpu PRIVATE Threads::Threads)
        add_test(NAME test_w120_c_slot0_and_5l_http_cpu COMMAND test_w120_c_slot0_and_5l_http_cpu)

        add_executable(test_w122b_c_5l_client_e2e_cpu tests/test_w122b_c_5l_client_e2e_cpu.cpp)
        target_include_directories(test_w122b_c_5l_client_e2e_cpu PRIVATE include pro7_sidecar third_party)
        target_compile_features(test_w122b_c_5l_client_e2e_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w122b_c_5l_client_e2e_cpu PRIVATE -Wall -Wextra -Werror
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
        target_link_options(test_w122b_c_5l_client_e2e_cpu PRIVATE -fsanitize=address,undefined)
        target_link_libraries(test_w122b_c_5l_client_e2e_cpu PRIVATE Threads::Threads rt)
        add_test(NAME test_w122b_c_5l_client_e2e_cpu COMMAND test_w122b_c_5l_client_e2e_cpu)

        # Wave-123 B: slab producer + POST /ingest against the sidecar's own Op 17/18 kernels (fiber emulator).
        add_executable(test_w123_b_5l_producer_e2e_cpu tests/test_w123_b_5l_producer_e2e_cpu.cpp)
        target_include_directories(test_w123_b_5l_producer_e2e_cpu PRIVATE include pro7_sidecar third_party)
        target_compile_features(test_w123_b_5l_producer_e2e_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w123_b_5l_producer_e2e_cpu PRIVATE -UNDEBUG -Wall -Wextra -Werror
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O2 -g)
        target_link_options(test_w123_b_5l_producer_e2e_cpu PRIVATE -fsanitize=address,undefined)
        target_link_libraries(test_w123_b_5l_producer_e2e_cpu PRIVATE Threads::Threads rt)
        add_test(NAME test_w123_b_5l_producer_e2e_cpu COMMAND test_w123_b_5l_producer_e2e_cpu)
    endif()

    # CPU-only: Wave-117 Track C XTX/host 432K Pro VII phase profiler, append routing, zero-copy O/LSE.
    # Pure C++20 + Pro7 IPC client header, ASan+UBSan.
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64" AND (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang"))
        add_executable(test_w117_c_432k_xtx_turbo_cpu tests/test_w117_c_432k_xtx_turbo_cpu.cpp)
        target_include_directories(test_w117_c_432k_xtx_turbo_cpu PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/pro7_sidecar
            ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
        target_compile_features(test_w117_c_432k_xtx_turbo_cpu PRIVATE cxx_std_20)
        target_compile_options(test_w117_c_432k_xtx_turbo_cpu PRIVATE -march=native -Wall -Wextra
            -fsanitize=address,undefined -fno-omit-frame-pointer -O1 -g)
        target_link_options(test_w117_c_432k_xtx_turbo_cpu PRIVATE -fsanitize=address,undefined)
        target_link_libraries(test_w117_c_432k_xtx_turbo_cpu PRIVATE Threads::Threads rt)
        add_test(NAME test_w117_c_432k_xtx_turbo_cpu COMMAND test_w117_c_432k_xtx_turbo_cpu)
    endif()

    # CPU-only: Wave-108-B Prefill rocket (async short snap, DIG window clamp, LEND MTP).
    add_executable(test_w108_rocket_cpu tests/test_w108_rocket_cpu.cpp)
    target_include_directories(test_w108_rocket_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_link_libraries(test_w108_rocket_cpu PRIVATE Threads::Threads)
    add_test(NAME test_w108_rocket_cpu COMMAND test_w108_rocket_cpu)

    # CPU-only: Wave-114-C NEFON_PREFILL_2048_PACK planner: exact Step-5 (chunk, SB) arena byte math
    # vs the live W113 d89a409 silicon line, hot-tier reserve table, pack engage/fail-closed matrix,
    # NEFON_SB_HOIST_* audit, B=4 SpecDepth per-row-mask bound. Pure C++20, ASan+UBSan.
    add_executable(test_w114_c_prefill2048_pack_cpu tests/test_w114_c_prefill2048_pack_cpu.cpp)
    target_include_directories(test_w114_c_prefill2048_pack_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w114_c_prefill2048_pack_cpu PRIVATE cxx_std_20)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(test_w114_c_prefill2048_pack_cpu PRIVATE -Wall -Wextra -Werror -Wpedantic
            -fsanitize=address,undefined -fno-omit-frame-pointer -O1 -g)
        target_link_options(test_w114_c_prefill2048_pack_cpu PRIVATE -fsanitize=address,undefined)
    endif()
    add_test(NAME test_w114_c_prefill2048_pack_cpu COMMAND test_w114_c_prefill2048_pack_cpu)

    # CPU-only: Wave-108-C Decode B=4 turbo (per-slot Batch-MTP stop guard, mixed-cohort BMTP, graph any-order).
    add_executable(test_w108_c_decode_b4_turbo_cpu tests/test_w108_c_decode_b4_turbo_cpu.cpp)
    target_include_directories(test_w108_c_decode_b4_turbo_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    if(NEFON_USE_HIP)
        target_include_directories(test_w108_c_decode_b4_turbo_cpu BEFORE PRIVATE ${NEFON_HIP_COMPAT_DIR})
        target_compile_definitions(test_w108_c_decode_b4_turbo_cpu PRIVATE NEFON_USE_HIP=1 __HIP_PLATFORM_AMD__=1)
        target_link_libraries(test_w108_c_decode_b4_turbo_cpu PRIVATE hip::host Threads::Threads)
    else()
        target_link_libraries(test_w108_c_decode_b4_turbo_cpu PRIVATE Threads::Threads)
    endif()
    add_test(NAME test_w108_c_decode_b4_turbo_cpu COMMAND test_w108_c_decode_b4_turbo_cpu)

    # CPU-only: Wave-108-E Live P0 kills (shared LoRA B=4, :answer decode-only, Hot-VRAM re-arm, V4 m=2/3 CPU stash).
    add_executable(test_w108_e_live_p0_kills_cpu tests/test_w108_e_live_p0_kills_cpu.cpp)
    target_include_directories(test_w108_e_live_p0_kills_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w108_e_live_p0_kills_cpu COMMAND test_w108_e_live_p0_kills_cpu)

    # CPU-only: Wave-108-F Prefill 6K+ speed & zero-spill gfx1100 kernel contracts.
    add_executable(test_w108_f_prefill_speed_cpu tests/test_w108_f_prefill_speed_cpu.cpp)
    target_include_directories(test_w108_f_prefill_speed_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    if(NEFON_USE_HIP)
        target_include_directories(test_w108_f_prefill_speed_cpu BEFORE PRIVATE ${NEFON_HIP_COMPAT_DIR})
        target_compile_definitions(test_w108_f_prefill_speed_cpu PRIVATE NEFON_USE_HIP=1 __HIP_PLATFORM_AMD__=1)
        target_link_libraries(test_w108_f_prefill_speed_cpu PRIVATE hip::host)
    endif()
    add_test(NAME test_w108_f_prefill_speed_cpu COMMAND test_w108_f_prefill_speed_cpu ${CMAKE_CURRENT_SOURCE_DIR})

    # CPU-only: Wave-108-G Decode M=16 verify & V4 speed contracts.
    add_executable(test_w108_g_decode_m16_and_v4_speed_cpu tests/test_w108_g_decode_m16_and_v4_speed_cpu.cpp)
    target_include_directories(test_w108_g_decode_m16_and_v4_speed_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    if(NEFON_USE_HIP)
        target_include_directories(test_w108_g_decode_m16_and_v4_speed_cpu BEFORE PRIVATE ${NEFON_HIP_COMPAT_DIR})
        target_compile_definitions(test_w108_g_decode_m16_and_v4_speed_cpu PRIVATE NEFON_USE_HIP=1 __HIP_PLATFORM_AMD__=1)
        target_link_libraries(test_w108_g_decode_m16_and_v4_speed_cpu PRIVATE hip::host)
    endif()
    add_test(NAME test_w108_g_decode_m16_and_v4_speed_cpu COMMAND test_w108_g_decode_m16_and_v4_speed_cpu)

    # CPU-only: Wave-108-H Long-context zero-collapse (H1..H7, 1G HugePages, W85 PFG, P1-C hot-alias, Pro7 auto crossover).
    add_executable(test_w108_h_longctx_zero_collapse_cpu tests/test_w108_h_longctx_zero_collapse_cpu.cpp)
    target_include_directories(test_w108_h_longctx_zero_collapse_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/pro7_sidecar
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    if(NEFON_USE_HIP)
        target_include_directories(test_w108_h_longctx_zero_collapse_cpu BEFORE PRIVATE ${NEFON_HIP_COMPAT_DIR})
        target_compile_definitions(test_w108_h_longctx_zero_collapse_cpu PRIVATE NEFON_USE_HIP=1 __HIP_PLATFORM_AMD__=1)
        target_link_libraries(test_w108_h_longctx_zero_collapse_cpu PRIVATE hip::host Threads::Threads rt)
    else()
        target_link_libraries(test_w108_h_longctx_zero_collapse_cpu PRIVATE Threads::Threads rt)
    endif()
    add_test(NAME test_w108_h_longctx_zero_collapse_cpu COMMAND test_w108_h_longctx_zero_collapse_cpu)

    # CPU-only: Wave-108-I Tool-peek & B=4 heterogeneous scheduler hardening.
    add_executable(test_w108_i_tool_peek_and_b4_scheduler_cpu tests/test_w108_i_tool_peek_and_b4_scheduler_cpu.cpp)
    target_include_directories(test_w108_i_tool_peek_and_b4_scheduler_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    if(NEFON_USE_HIP)
        target_include_directories(test_w108_i_tool_peek_and_b4_scheduler_cpu BEFORE PRIVATE ${NEFON_HIP_COMPAT_DIR})
        target_compile_definitions(test_w108_i_tool_peek_and_b4_scheduler_cpu PRIVATE NEFON_USE_HIP=1 __HIP_PLATFORM_AMD__=1)
        target_link_libraries(test_w108_i_tool_peek_and_b4_scheduler_cpu PRIVATE hip::host Threads::Threads)
    else()
        target_link_libraries(test_w108_i_tool_peek_and_b4_scheduler_cpu PRIVATE Threads::Threads)
    endif()
    add_test(NAME test_w108_i_tool_peek_and_b4_scheduler_cpu COMMAND test_w108_i_tool_peek_and_b4_scheduler_cpu)

    # CPU-only: Wave-108-K WSP2 loader & Pro VII Brain Coprocessor protocol headers.
    add_executable(test_w108_k_wsp2_pro7_brain_cpu tests/test_w108_k_wsp2_pro7_brain_cpu.cpp)
    target_include_directories(test_w108_k_wsp2_pro7_brain_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/pro7_sidecar
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w108_k_wsp2_pro7_brain_cpu COMMAND test_w108_k_wsp2_pro7_brain_cpu)

    # CPU-only: Wave-144-C GDP-H3 flush4 pulse, zero-SVD het-state INT8_SYM, AG (alpha, max_r, delta_kld) guard.
    add_executable(test_w144_c_gdp_flush4_hetstate_ag_cpu tests/test_w144_c_gdp_flush4_hetstate_ag_cpu.cpp)
    target_include_directories(test_w144_c_gdp_flush4_hetstate_ag_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME test_w144_c_gdp_flush4_hetstate_ag_cpu COMMAND test_w144_c_gdp_flush4_hetstate_ag_cpu)

    # CPU-only: Wave-145-C F2 BLOCK_SCALED_INT16_POW2 Chunkwise-WY GDP-H3 LDS ref + F3 fused gate+res+sum_sq.
    add_executable(test_w145_c_wy_gdp_lds_and_f3_cpu tests/test_w145_c_wy_gdp_lds_and_f3_cpu.cpp)
    target_include_directories(test_w145_c_wy_gdp_lds_and_f3_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w145_c_wy_gdp_lds_and_f3_cpu PRIVATE cxx_std_20)
    target_compile_options(test_w145_c_wy_gdp_lds_and_f3_cpu PRIVATE
        -Wall -Wextra -Werror -Wpedantic -UNDEBUG
        -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
    target_link_options(test_w145_c_wy_gdp_lds_and_f3_cpu PRIVATE -fsanitize=address,undefined)
    add_test(NAME test_w145_c_wy_gdp_lds_and_f3_cpu COMMAND test_w145_c_wy_gdp_lds_and_f3_cpu)

    # CPU-only: Wave-146-A live wiring of F1 col-tiled QKV+Gate, F2 BS_INT16 WY-LDS adapters, F3 inv_rms handoff, RegionTable, N101-H91C MALL NT guard.
    add_executable(test_w146_a_f1_f2_f3_wiring_cpu tests/test_w146_a_f1_f2_f3_wiring_cpu.cpp)
    target_include_directories(test_w146_a_f1_f2_f3_wiring_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w146_a_f1_f2_f3_wiring_cpu PRIVATE cxx_std_20)
    target_compile_options(test_w146_a_f1_f2_f3_wiring_cpu PRIVATE
        -Wall -Wextra -Werror -Wpedantic -UNDEBUG
        -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
    target_link_options(test_w146_a_f1_f2_f3_wiring_cpu PRIVATE -fsanitize=address,undefined)
    add_test(NAME test_w146_a_f1_f2_f3_wiring_cpu COMMAND test_w146_a_f1_f2_f3_wiring_cpu)

    # CPU-only: Wave-148-A forensic regression & B=4 M=12 parity suite for W146-A F1/F2/F3 fixes.
    add_executable(test_w148_a_f1_f2_f3_b4_parity_cpu tests/test_w148_a_f1_f2_f3_b4_parity_cpu.cpp)
    target_include_directories(test_w148_a_f1_f2_f3_b4_parity_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w148_a_f1_f2_f3_b4_parity_cpu PRIVATE cxx_std_20)
    target_compile_options(test_w148_a_f1_f2_f3_b4_parity_cpu PRIVATE
        -Wall -Wextra -Werror -Wpedantic -UNDEBUG
        -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
    target_link_options(test_w148_a_f1_f2_f3_b4_parity_cpu PRIVATE -fsanitize=address,undefined)
    add_test(NAME test_w148_a_f1_f2_f3_b4_parity_cpu COMMAND test_w148_a_f1_f2_f3_b4_parity_cpu)

    # CPU-only: Wave-150-A live unblock parity suite for F2 (batch_delta_active), F3 (WideRes FP24), and HMM observer.
    add_executable(test_w150_a_f2_delta_f3_wideres_cpu tests/test_w150_a_f2_delta_f3_wideres_cpu.cpp)
    target_include_directories(test_w150_a_f2_delta_f3_wideres_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w150_a_f2_delta_f3_wideres_cpu PRIVATE cxx_std_20)
    target_compile_options(test_w150_a_f2_delta_f3_wideres_cpu PRIVATE
        -Wall -Wextra -Werror -Wpedantic -UNDEBUG
        -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
    target_link_options(test_w150_a_f2_delta_f3_wideres_cpu PRIVATE -fsanitize=address,undefined)
    target_link_libraries(test_w150_a_f2_delta_f3_wideres_cpu PRIVATE Threads::Threads)
    add_test(NAME test_w150_a_f2_delta_f3_wideres_cpu COMMAND test_w150_a_f2_delta_f3_wideres_cpu)

    # CPU-only: Wave-151-B live unlock parity suite for F2 (ro_ghost + pre_state + m0_delta), F3 (WideRes FP24 full non-decensor), and F1-EXL3 C4_K64_SWZ.
    add_executable(test_w151_b_f1_exl3_f2_ghost_f3_full_cpu tests/test_w151_b_f1_exl3_f2_ghost_f3_full_cpu.cpp)
    target_include_directories(test_w151_b_f1_exl3_f2_ghost_f3_full_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w151_b_f1_exl3_f2_ghost_f3_full_cpu PRIVATE cxx_std_20)
    target_compile_options(test_w151_b_f1_exl3_f2_ghost_f3_full_cpu PRIVATE
        -Wall -Wextra -Werror -Wpedantic -UNDEBUG
        -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
    target_link_options(test_w151_b_f1_exl3_f2_ghost_f3_full_cpu PRIVATE -fsanitize=address,undefined)
    add_test(NAME test_w151_b_f1_exl3_f2_ghost_f3_full_cpu COMMAND test_w151_b_f1_exl3_f2_ghost_f3_full_cpu)

    # CPU-only: Wave-152-A live unlock parity suite for F2 (slow_head_mask_active FP32/BS-INT16 hybrid) and F3 (mixer-side dec.valid() false-reject lift + decensor-fused building block).
    add_executable(test_w152_a_f2_slowmask_f3_decensor_cpu tests/test_w152_a_f2_slowmask_f3_decensor_cpu.cpp)
    target_include_directories(test_w152_a_f2_slowmask_f3_decensor_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w152_a_f2_slowmask_f3_decensor_cpu PRIVATE cxx_std_20)
    target_compile_options(test_w152_a_f2_slowmask_f3_decensor_cpu PRIVATE
        -Wall -Wextra -Werror -Wpedantic -Wno-unknown-pragmas -UNDEBUG
        -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
    target_link_options(test_w152_a_f2_slowmask_f3_decensor_cpu PRIVATE -fsanitize=address,undefined)
    add_test(NAME test_w152_a_f2_slowmask_f3_decensor_cpu COMMAND test_w152_a_f2_slowmask_f3_decensor_cpu)

    # CPU-only: Wave-154-A Ragged F2 + F3 Any-M shape unlock + Live B=4 SunBlockVerifier (arXiv:2403.10444).
    add_executable(test_w154_a_f2_ragged_f3_shape_and_b4_blockverify_cpu tests/test_w154_a_f2_ragged_f3_shape_and_b4_blockverify_cpu.cpp)
    target_include_directories(test_w154_a_f2_ragged_f3_shape_and_b4_blockverify_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w154_a_f2_ragged_f3_shape_and_b4_blockverify_cpu PRIVATE cxx_std_20)
    target_compile_options(test_w154_a_f2_ragged_f3_shape_and_b4_blockverify_cpu PRIVATE
        -Wall -Wextra -Werror -Wpedantic -UNDEBUG
        -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
    target_link_options(test_w154_a_f2_ragged_f3_shape_and_b4_blockverify_cpu PRIVATE -fsanitize=address,undefined)
    add_test(NAME test_w154_a_f2_ragged_f3_shape_and_b4_blockverify_cpu COMMAND test_w154_a_f2_ragged_f3_shape_and_b4_blockverify_cpu)

    # CPU-only: Wave-154-B live non-persistent ToolTextUnescape fix, cross-corpus MTP+Copy follow(), and SIEVE_GHOST prefix eviction wiring.
    add_executable(test_w154_b_tooltext_follow_and_sieve_live_cpu tests/test_w154_b_tooltext_follow_and_sieve_live_cpu.cpp)
    target_include_directories(test_w154_b_tooltext_follow_and_sieve_live_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    if(NEFON_USE_HIP)
        target_include_directories(test_w154_b_tooltext_follow_and_sieve_live_cpu BEFORE PRIVATE ${NEFON_HIP_COMPAT_DIR})
        target_compile_definitions(test_w154_b_tooltext_follow_and_sieve_live_cpu PRIVATE NEFON_USE_HIP=1 __HIP_PLATFORM_AMD__=1)
        target_link_libraries(test_w154_b_tooltext_follow_and_sieve_live_cpu PRIVATE hip::host Threads::Threads)
    else()
        target_link_libraries(test_w154_b_tooltext_follow_and_sieve_live_cpu PRIVATE CUDA::cudart Threads::Threads)
    endif()
    target_compile_features(test_w154_b_tooltext_follow_and_sieve_live_cpu PRIVATE cxx_std_20)
    target_compile_options(test_w154_b_tooltext_follow_and_sieve_live_cpu PRIVATE
        -Wall -Wextra -Werror -Wno-pedantic -UNDEBUG
        -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
    target_link_options(test_w154_b_tooltext_follow_and_sieve_live_cpu PRIVATE -fsanitize=address,undefined)
    add_test(NAME test_w154_b_tooltext_follow_and_sieve_live_cpu COMMAND test_w154_b_tooltext_follow_and_sieve_live_cpu)

    # CPU-only: Wave-154-C live opt-in wiring of W153-D BBRv1+CoDel + Homa SRPT + W153-B MstepCoalescer in Pro7IpcClient + W153-C 112 KiB SeqlockFenwickTree.
    add_executable(test_w154_c_pro7_bbr_homa_and_fenwick_live_cpu tests/test_w154_c_pro7_bbr_homa_and_fenwick_live_cpu.cpp)
    target_include_directories(test_w154_c_pro7_bbr_homa_and_fenwick_live_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/pro7_sidecar)
    target_compile_features(test_w154_c_pro7_bbr_homa_and_fenwick_live_cpu PRIVATE cxx_std_20)
    target_link_libraries(test_w154_c_pro7_bbr_homa_and_fenwick_live_cpu PRIVATE Threads::Threads)
    target_compile_options(test_w154_c_pro7_bbr_homa_and_fenwick_live_cpu PRIVATE
        -Wall -Wextra -Werror -Wpedantic -UNDEBUG
        -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
    target_link_options(test_w154_c_pro7_bbr_homa_and_fenwick_live_cpu PRIVATE -fsanitize=address,undefined)
    add_test(NAME test_w154_c_pro7_bbr_homa_and_fenwick_live_cpu COMMAND test_w154_c_pro7_bbr_homa_and_fenwick_live_cpu)

    # CPU-only: Wave-154-D (CONTRACT_53) Eytzinger+PEF+WaveletMatrix512 + SuRF + FASTER HybridLog/CPR + FSST + BitWeaving/H+V.
    add_executable(test_w154_d_eytzpef_surf_faster_fsst_bitweaving_cpu tests/test_w154_d_eytzpef_surf_faster_fsst_bitweaving_cpu.cpp)
    target_include_directories(test_w154_d_eytzpef_surf_faster_fsst_bitweaving_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(test_w154_d_eytzpef_surf_faster_fsst_bitweaving_cpu PRIVATE cxx_std_20)
    target_compile_options(test_w154_d_eytzpef_surf_faster_fsst_bitweaving_cpu PRIVATE
        -Wall -Wextra -Werror -Wpedantic -UNDEBUG
        -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
    target_link_options(test_w154_d_eytzpef_surf_faster_fsst_bitweaving_cpu PRIVATE -fsanitize=address,undefined)
    add_test(NAME test_w154_d_eytzpef_surf_faster_fsst_bitweaving_cpu COMMAND test_w154_d_eytzpef_surf_faster_fsst_bitweaving_cpu)

    # CPU-only: Wave-152-B AQL-2 Turbo Spin (NEFON_B4_AQL2_TURBO_SPIN_US, 0-yield fast-step proof) + w124 Zero-Exec
    # graph_entry + Op 20 Diff-Cache-KV host-side IPC client round-trip against an in-memory SHM mock sidecar.
    add_executable(test_w152_b_aql2_turbo_and_op20_client_cpu tests/test_w152_b_aql2_turbo_and_op20_client_cpu.cpp)
    target_include_directories(test_w152_b_aql2_turbo_and_op20_client_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/pro7_sidecar
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w152_b_aql2_turbo_and_op20_client_cpu PRIVATE cxx_std_20)
    target_link_libraries(test_w152_b_aql2_turbo_and_op20_client_cpu PRIVATE Threads::Threads rt)
    target_compile_options(test_w152_b_aql2_turbo_and_op20_client_cpu PRIVATE
        -Wall -Wextra -Werror -Wpedantic -UNDEBUG
        -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
    target_link_options(test_w152_b_aql2_turbo_and_op20_client_cpu PRIVATE -fsanitize=address,undefined)
    add_test(NAME test_w152_b_aql2_turbo_and_op20_client_cpu COMMAND test_w152_b_aql2_turbo_and_op20_client_cpu)

    # CPU-only: Wave-152-C (V29 + V30) Exact Zolo-PD Polar (AGM/Landen elliptic, r = 8) + Bunch-Kaufman Inertia
    # + Hager-Higham Block t=4 1-Norm + Ruiz-Knight L2 Equilibration/EXL3 Lattice + Eisenberg-Gale Fisher Allocator (0% GPU).
    add_executable(test_w152_c_zolopd_ruiz_fisher_cpu tests/test_w152_c_zolopd_ruiz_fisher_cpu.cpp)
    target_include_directories(test_w152_c_zolopd_ruiz_fisher_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w152_c_zolopd_ruiz_fisher_cpu PRIVATE cxx_std_20)
    target_compile_options(test_w152_c_zolopd_ruiz_fisher_cpu PRIVATE
        -Wall -Wextra -Werror -Wpedantic -UNDEBUG
        -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
    target_link_options(test_w152_c_zolopd_ruiz_fisher_cpu PRIVATE -fsanitize=address,undefined)
    add_test(NAME test_w152_c_zolopd_ruiz_fisher_cpu COMMAND test_w152_c_zolopd_ruiz_fisher_cpu)

    # CPU-only: Wave-152-D Z38/Z41/Z42 + H231 Streaming Telemetry, Zero-Overhead Filters & Causal Per-Layer Adaptive HotPerm Pack.
    add_executable(test_w152_d_gk_ddsketch_fuse8_layeralpha_cpu tests/test_w152_d_gk_ddsketch_fuse8_layeralpha_cpu.cpp)
    target_include_directories(test_w152_d_gk_ddsketch_fuse8_layeralpha_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w152_d_gk_ddsketch_fuse8_layeralpha_cpu PRIVATE cxx_std_20)
    target_compile_options(test_w152_d_gk_ddsketch_fuse8_layeralpha_cpu PRIVATE
        -Wall -Wextra -Werror -Wpedantic -UNDEBUG
        -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
    target_link_options(test_w152_d_gk_ddsketch_fuse8_layeralpha_cpu PRIVATE -fsanitize=address,undefined)
    add_test(NAME test_w152_d_gk_ddsketch_fuse8_layeralpha_cpu COMMAND test_w152_d_gk_ddsketch_fuse8_layeralpha_cpu)

    # CPU-only: Wave-153-E MegaSlot adaptation of oMLX #7347 (Sun BlockVerify, LazyToolText, MtpCopyFollow, SchnellspurV2Wide256).
    add_executable(test_w153_e_block_verify_tool_copy_follow_cpu tests/test_w153_e_block_verify_tool_copy_follow_cpu.cpp)
    target_include_directories(test_w153_e_block_verify_tool_copy_follow_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w153_e_block_verify_tool_copy_follow_cpu PRIVATE cxx_std_20)
    target_compile_options(test_w153_e_block_verify_tool_copy_follow_cpu PRIVATE
        -Wall -Wextra -Werror -Wpedantic -UNDEBUG
        -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
    target_link_options(test_w153_e_block_verify_tool_copy_follow_cpu PRIVATE -fsanitize=address,undefined)
    add_test(NAME test_w153_e_block_verify_tool_copy_follow_cpu COMMAND test_w153_e_block_verify_tool_copy_follow_cpu)

    # CPU-only: Wave-153-A AQL-2 Zero-Exec on batch_verify_graph_cache_ + live NEFON_MOE_GLOBAL_COLD_MIN_PER_LAYER wiring.
    add_executable(test_w153_a_aql2_verify_zeroexec_and_hybmin8_cpu tests/test_w153_a_aql2_verify_zeroexec_and_hybmin8_cpu.cpp)
    target_include_directories(test_w153_a_aql2_verify_zeroexec_and_hybmin8_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w153_a_aql2_verify_zeroexec_and_hybmin8_cpu PRIVATE cxx_std_20)
    target_compile_options(test_w153_a_aql2_verify_zeroexec_and_hybmin8_cpu PRIVATE
        -Wall -Wextra -Werror -Wpedantic -UNDEBUG
        -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
    target_link_options(test_w153_a_aql2_verify_zeroexec_and_hybmin8_cpu PRIVATE -fsanitize=address,undefined)
    add_test(NAME test_w153_a_aql2_verify_zeroexec_and_hybmin8_cpu COMMAND test_w153_a_aql2_verify_zeroexec_and_hybmin8_cpu)

    # CPU-only: Wave-153-B (N113-H252B/H260B/H258A) Dual-Sink Ruiz FP16 Anchors + OCuLink ALP_RD 0-ULP Scales & M-Step Coalescer.
    add_executable(test_w153_b_dualsink_and_oculink_alprd_cpu tests/test_w153_b_dualsink_and_oculink_alprd_cpu.cpp)
    target_include_directories(test_w153_b_dualsink_and_oculink_alprd_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(test_w153_b_dualsink_and_oculink_alprd_cpu PRIVATE cxx_std_20)
    target_compile_options(test_w153_b_dualsink_and_oculink_alprd_cpu PRIVATE
        -Wall -Wextra -Werror -Wpedantic -UNDEBUG
        -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
    target_link_options(test_w153_b_dualsink_and_oculink_alprd_cpu PRIVATE -fsanitize=address,undefined)
    add_test(NAME test_w153_b_dualsink_and_oculink_alprd_cpu COMMAND test_w153_b_dualsink_and_oculink_alprd_cpu)

    # CPU-only: Wave-153-C (N113-H250B / N113-H246B / N114-H274) Truncated-c2 Hybrid Roaring + SIEVE_GHOST + AnchorHash (4 KiB) + Seqlock Fenwick BIT (112 KiB).
    add_executable(test_w153_c_roaring_sieve_anchorhash_fenwick_cpu tests/test_w153_c_roaring_sieve_anchorhash_fenwick_cpu.cpp)
    target_include_directories(test_w153_c_roaring_sieve_anchorhash_fenwick_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w153_c_roaring_sieve_anchorhash_fenwick_cpu PRIVATE cxx_std_20)
    target_link_libraries(test_w153_c_roaring_sieve_anchorhash_fenwick_cpu PRIVATE Threads::Threads)
    target_compile_options(test_w153_c_roaring_sieve_anchorhash_fenwick_cpu PRIVATE
        -Wall -Wextra -Werror -Wpedantic -UNDEBUG
        -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
    target_link_options(test_w153_c_roaring_sieve_anchorhash_fenwick_cpu PRIVATE -fsanitize=address,undefined)
    add_test(NAME test_w153_c_roaring_sieve_anchorhash_fenwick_cpu COMMAND test_w153_c_roaring_sieve_anchorhash_fenwick_cpu)

    # CPU-only: Wave-153-D N113-Z47/Z48/V33/Z52 BBRv1+CoDel + TLSF O(1) + Homa SRPT + 16 MiB Bip Buffer + Moser-Tardos LLL + Wynn epsilon.
    add_executable(test_w153_d_bbr_codel_tlsf_homa_bip_lll_cpu tests/test_w153_d_bbr_codel_tlsf_homa_bip_lll_cpu.cpp)
    target_include_directories(test_w153_d_bbr_codel_tlsf_homa_bip_lll_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(test_w153_d_bbr_codel_tlsf_homa_bip_lll_cpu PRIVATE cxx_std_20)
    target_compile_options(test_w153_d_bbr_codel_tlsf_homa_bip_lll_cpu PRIVATE
        -Wall -Wextra -Werror -Wpedantic -UNDEBUG
        -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
    target_link_options(test_w153_d_bbr_codel_tlsf_homa_bip_lll_cpu PRIVATE -fsanitize=address,undefined)
    add_test(NAME test_w153_d_bbr_codel_tlsf_homa_bip_lll_cpu COMMAND test_w153_d_bbr_codel_tlsf_homa_bip_lll_cpu)

    # CPU-only: Wave-146-D N102-Z8 Wave32 rANS + N101-H96A Slow-79 Kahan/Fast-689 BLK-INT8 + V20-C1 Whittle B=4 scheduler.
    add_executable(test_w146_d_rans_kahan_whittle_cpu tests/test_w146_d_rans_kahan_whittle_cpu.cpp)
    target_include_directories(test_w146_d_rans_kahan_whittle_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w146_d_rans_kahan_whittle_cpu PRIVATE cxx_std_20)
    target_compile_options(test_w146_d_rans_kahan_whittle_cpu PRIVATE
        -Wall -Wextra -Werror -Wpedantic -UNDEBUG
        -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
    target_link_options(test_w146_d_rans_kahan_whittle_cpu PRIVATE -fsanitize=address,undefined)
    add_test(NAME test_w146_d_rans_kahan_whittle_cpu COMMAND test_w146_d_rans_kahan_whittle_cpu)

    # CPU-only: Wave-147-A ZOOM24-2 SAM/DAWG substring-splice KV reuse + live W146-D Whittle eviction in PrefixDiskSpill.
    add_executable(test_w147_a_sam_dawg_and_whittle_live_cpu
        tests/test_w147_a_sam_dawg_and_whittle_live_cpu.cpp csrc/runtime/prefix_disk_spill.cpp)
    target_include_directories(test_w147_a_sam_dawg_and_whittle_live_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w147_a_sam_dawg_and_whittle_live_cpu PRIVATE cxx_std_20)
    target_compile_options(test_w147_a_sam_dawg_and_whittle_live_cpu PRIVATE
        -Wall -Wextra -Werror -Wpedantic -UNDEBUG
        -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
    target_link_options(test_w147_a_sam_dawg_and_whittle_live_cpu PRIVATE -fsanitize=address,undefined)
    target_link_libraries(test_w147_a_sam_dawg_and_whittle_live_cpu PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
    add_test(NAME test_w147_a_sam_dawg_and_whittle_live_cpu COMMAND test_w147_a_sam_dawg_and_whittle_live_cpu)

    # CPU-only: Wave-147-B V22-A Hybrid Symplectic Stormer-Verlet Slow-79 + H161A Entropy-Gated Dyn-K MoE Router.
    add_executable(test_w147_b_verlet_and_dynk_cpu tests/test_w147_b_verlet_and_dynk_cpu.cpp)
    target_include_directories(test_w147_b_verlet_and_dynk_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w147_b_verlet_and_dynk_cpu PRIVATE cxx_std_20)
    target_compile_options(test_w147_b_verlet_and_dynk_cpu PRIVATE
        -Wall -Wextra -Werror -Wpedantic -UNDEBUG
        -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
    target_link_options(test_w147_b_verlet_and_dynk_cpu PRIVATE -fsanitize=address,undefined)
    add_test(NAME test_w147_b_verlet_and_dynk_cpu COMMAND test_w147_b_verlet_and_dynk_cpu)

    # CPU-only: Wave-147-C ZOOM24-3 Exact Hawkes Avalanche Governor + V22-C Blackwell 4D Multi-SLA Controller.
    add_executable(test_w147_c_hawkes_blackwell_cpu tests/test_w147_c_hawkes_blackwell_cpu.cpp)
    target_include_directories(test_w147_c_hawkes_blackwell_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w147_c_hawkes_blackwell_cpu PRIVATE cxx_std_20)
    target_compile_options(test_w147_c_hawkes_blackwell_cpu PRIVATE
        -Wall -Wextra -Werror -Wpedantic -UNDEBUG
        -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
    target_link_options(test_w147_c_hawkes_blackwell_cpu PRIVATE -fsanitize=address,undefined)
    add_test(NAME test_w147_c_hawkes_blackwell_cpu COMMAND test_w147_c_hawkes_blackwell_cpu)

    # CPU-only: Wave-148-B H177B Log-Space 5-State HMM Joint (M,K,R,alpha_wsp) Controller + live W147-C hook helper.
    add_executable(test_w148_b_hmm_and_live_gov_cpu tests/test_w148_b_hmm_and_live_gov_cpu.cpp)
    target_include_directories(test_w148_b_hmm_and_live_gov_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w148_b_hmm_and_live_gov_cpu PRIVATE cxx_std_20)
    target_compile_options(test_w148_b_hmm_and_live_gov_cpu PRIVATE
        -Wall -Wextra -Werror -Wpedantic -UNDEBUG
        -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
    target_link_options(test_w148_b_hmm_and_live_gov_cpu PRIVATE -fsanitize=address,undefined)
    target_link_libraries(test_w148_b_hmm_and_live_gov_cpu PRIVATE Threads::Threads)
    add_test(NAME test_w148_b_hmm_and_live_gov_cpu COMMAND test_w148_b_hmm_and_live_gov_cpu)

    # CPU-only: Wave-147-D V22-B1 BvN TDM switch + V22-B2 GF(256) fountain + H161C HYBRID_MIN8 cold floor.
    add_executable(test_w147_d_bvn_fountain_hybcold_cpu tests/test_w147_d_bvn_fountain_hybcold_cpu.cpp)
    target_include_directories(test_w147_d_bvn_fountain_hybcold_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w147_d_bvn_fountain_hybcold_cpu PRIVATE cxx_std_20)
    target_compile_options(test_w147_d_bvn_fountain_hybcold_cpu PRIVATE
        -Wall -Wextra -Werror -Wpedantic -UNDEBUG
        -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
    target_link_options(test_w147_d_bvn_fountain_hybcold_cpu PRIVATE -fsanitize=address,undefined)
    add_test(NAME test_w147_d_bvn_fountain_hybcold_cpu COMMAND test_w147_d_bvn_fountain_hybcold_cpu)

    # CPU-only: Wave-148-C ZOOM30-1 FastCDC (Gear dual-mask avg=1024) + ZOOM30-3 Savitzky-Golay + RANSAC_300 telemetry.
    add_executable(test_w148_c_fastcdc_and_sgransac_cpu tests/test_w148_c_fastcdc_and_sgransac_cpu.cpp)
    target_include_directories(test_w148_c_fastcdc_and_sgransac_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w148_c_fastcdc_and_sgransac_cpu PRIVATE cxx_std_20)
    target_compile_options(test_w148_c_fastcdc_and_sgransac_cpu PRIVATE
        -Wall -Wextra -Werror -Wpedantic -UNDEBUG
        -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
    target_link_options(test_w148_c_fastcdc_and_sgransac_cpu PRIVATE -fsanitize=address,undefined)
    add_test(NAME test_w148_c_fastcdc_and_sgransac_cpu COMMAND test_w148_c_fastcdc_and_sgransac_cpu)

    # CPU-only: Wave-148-D V23-C HNF/SNF LDS+GDDR6 verifier + V23-B1 Edmonds matroid co-scheduler + V23-B2 Lovasz submodular cache & SFM.
    add_executable(test_w148_d_snf_matroid_lovasz_cpu tests/test_w148_d_snf_matroid_lovasz_cpu.cpp)
    target_include_directories(test_w148_d_snf_matroid_lovasz_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w148_d_snf_matroid_lovasz_cpu PRIVATE cxx_std_20)
    target_compile_options(test_w148_d_snf_matroid_lovasz_cpu PRIVATE
        -Wall -Wextra -Werror -Wpedantic -UNDEBUG
        -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
    target_link_options(test_w148_d_snf_matroid_lovasz_cpu PRIVATE -fsanitize=address,undefined)
    add_test(NAME test_w148_d_snf_matroid_lovasz_cpu COMMAND test_w148_d_snf_matroid_lovasz_cpu)

    # CPU-only: Wave-149-A H180A Parseval WHT-64 NoPE-DSA Q·K^T + V24-B Remez deg 5/7 exp, even deg 6 SiLU & Pade [3/4].
    add_executable(test_w149_a_parseval_wht_and_remez_cpu tests/test_w149_a_parseval_wht_and_remez_cpu.cpp)
    target_include_directories(test_w149_a_parseval_wht_and_remez_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w149_a_parseval_wht_and_remez_cpu PRIVATE cxx_std_20)
    target_compile_options(test_w149_a_parseval_wht_and_remez_cpu PRIVATE
        -Wall -Wextra -Werror -Wpedantic -UNDEBUG
        -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
    target_link_options(test_w149_a_parseval_wht_and_remez_cpu PRIVATE -fsanitize=address,undefined)
    add_test(NAME test_w149_a_parseval_wht_and_remez_cpu COMMAND test_w149_a_parseval_wht_and_remez_cpu)

    # CPU-only: Wave-149-B V25-A preconditioned Pock-Chambolle PDHG + V25-C1 zero-float rational Sturm + V25-C2 per-chip Dilworth DAG queues.
    add_executable(test_w149_b_pdhg_sturm_dilworth_cpu tests/test_w149_b_pdhg_sturm_dilworth_cpu.cpp)
    target_include_directories(test_w149_b_pdhg_sturm_dilworth_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w149_b_pdhg_sturm_dilworth_cpu PRIVATE cxx_std_20)
    target_compile_options(test_w149_b_pdhg_sturm_dilworth_cpu PRIVATE
        -Wall -Wextra -Werror -Wpedantic -UNDEBUG
        -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
    target_link_options(test_w149_b_pdhg_sturm_dilworth_cpu PRIVATE -fsanitize=address,undefined)
    add_test(NAME test_w149_b_pdhg_sturm_dilworth_cpu COMMAND test_w149_b_pdhg_sturm_dilworth_cpu)

    # CPU-only: Wave-149-C ZOOM31-1 Hodge-DEC thrash auditor + ZOOM31-2 O(n) PAVA calibrator + ZOOM31-3 D* Lite replanner & storm guard.
    add_executable(test_w149_c_hodge_pava_dstar_cpu tests/test_w149_c_hodge_pava_dstar_cpu.cpp)
    target_include_directories(test_w149_c_hodge_pava_dstar_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w149_c_hodge_pava_dstar_cpu PRIVATE cxx_std_20)
    target_compile_options(test_w149_c_hodge_pava_dstar_cpu PRIVATE
        -Wall -Wextra -Werror -Wpedantic -UNDEBUG
        -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
    target_link_options(test_w149_c_hodge_pava_dstar_cpu PRIVATE -fsanitize=address,undefined)
    add_test(NAME test_w149_c_hodge_pava_dstar_cpu COMMAND test_w149_c_hodge_pava_dstar_cpu)

    # CPU-only: Wave-149-D V24-A LLL+Babai EXL3 quantizer + V24-C1 Shapley-Folkman 14,336-expert allocator + V24-C2 Drazin/Kemeny tier cut.
    add_executable(test_w149_d_lll_shapley_kemeny_cpu tests/test_w149_d_lll_shapley_kemeny_cpu.cpp)
    target_include_directories(test_w149_d_lll_shapley_kemeny_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w149_d_lll_shapley_kemeny_cpu PRIVATE cxx_std_20)
    target_compile_options(test_w149_d_lll_shapley_kemeny_cpu PRIVATE
        -Wall -Wextra -Werror -Wpedantic -UNDEBUG
        -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
    target_link_options(test_w149_d_lll_shapley_kemeny_cpu PRIVATE -fsanitize=address,undefined)
    add_test(NAME test_w149_d_lll_shapley_kemeny_cpu COMMAND test_w149_d_lll_shapley_kemeny_cpu)

    # CPU-only: Wave-150-B (H154) Pro7Opcode::DiffCacheKvRefresh=20 + Dirty/Border 0xC000 + TVD=0 planner/verifier (0% GPU).
    add_executable(test_w150_b_diffcache_kv_cpu tests/test_w150_b_diffcache_kv_cpu.cpp)
    target_include_directories(test_w150_b_diffcache_kv_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/pro7_sidecar
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w150_b_diffcache_kv_cpu PRIVATE cxx_std_20)
    target_link_libraries(test_w150_b_diffcache_kv_cpu PRIVATE Threads::Threads rt)
    target_compile_options(test_w150_b_diffcache_kv_cpu PRIVATE
        -Wall -Wextra -Werror -Wpedantic -UNDEBUG
        -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
    target_link_options(test_w150_b_diffcache_kv_cpu PRIVATE -fsanitize=address,undefined)
    add_test(NAME test_w150_b_diffcache_kv_cpu COMMAND test_w150_b_diffcache_kv_cpu)

    # CPU-only: Wave-150-C H199A fused Gate+Up+SwiGLU + H198A 1.58-bit ternary (3^5=243<=256) B=8 M=6 & TOP64 TVD=0.
    add_executable(test_w150_c_fused_gate_up_swiglu_and_ternary158_cpu tests/test_w150_c_fused_gate_up_swiglu_and_ternary158_cpu.cpp)
    target_include_directories(test_w150_c_fused_gate_up_swiglu_and_ternary158_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w150_c_fused_gate_up_swiglu_and_ternary158_cpu PRIVATE cxx_std_20)
    target_compile_options(test_w150_c_fused_gate_up_swiglu_and_ternary158_cpu PRIVATE
        -Wall -Wextra -Werror -Wpedantic -UNDEBUG
        -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
    target_link_options(test_w150_c_fused_gate_up_swiglu_and_ternary158_cpu PRIVATE -fsanitize=address,undefined)
    add_test(NAME test_w150_c_fused_gate_up_swiglu_and_ternary158_cpu COMMAND test_w150_c_fused_gate_up_swiglu_and_ternary158_cpu)

    # CPU-only: Wave-150-D CONTRACT_50 (V26 + Z32) Safeguarded AA(m) + Zero-Float Octagon DBM + Lugannani-Rice + Blahut-Arimoto & GMRES(20)+ILU(0).
    add_executable(test_w150_d_aa_octagon_saddlepoint_ba_cpu tests/test_w150_d_aa_octagon_saddlepoint_ba_cpu.cpp)
    target_include_directories(test_w150_d_aa_octagon_saddlepoint_ba_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w150_d_aa_octagon_saddlepoint_ba_cpu PRIVATE cxx_std_20)
    target_compile_options(test_w150_d_aa_octagon_saddlepoint_ba_cpu PRIVATE
        -Wall -Wextra -Werror -Wpedantic -UNDEBUG
        -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
    target_link_options(test_w150_d_aa_octagon_saddlepoint_ba_cpu PRIVATE -fsanitize=address,undefined)
    add_test(NAME test_w150_d_aa_octagon_saddlepoint_ba_cpu COMMAND test_w150_d_aa_octagon_saddlepoint_ba_cpu)

    # CPU-only: Wave-151-A AQL-2 async submit/wait split (no 7 ms BLOCKED sleep) + bounded SIGTERM join guard.
    add_executable(test_w151_a_aql2_async_and_shutdown_cpu tests/test_w151_a_aql2_async_and_shutdown_cpu.cpp)
    target_include_directories(test_w151_a_aql2_async_and_shutdown_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(test_w151_a_aql2_async_and_shutdown_cpu PRIVATE cxx_std_20)
    target_link_libraries(test_w151_a_aql2_async_and_shutdown_cpu PRIVATE Threads::Threads)
    target_compile_options(test_w151_a_aql2_async_and_shutdown_cpu PRIVATE
        -Wall -Wextra -Werror -Wpedantic -UNDEBUG
        -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
    target_link_options(test_w151_a_aql2_async_and_shutdown_cpu PRIVATE -fsanitize=address,undefined)
    add_test(NAME test_w151_a_aql2_async_and_shutdown_cpu COMMAND test_w151_a_aql2_async_and_shutdown_cpu)

    # CPU-only: Wave-151-C (N112-Z36 / N113-H213) GP_MATERN52_EI 3D Auto-Tuner + SYS_RESAMPLE_PF(256) + RCU_CAPPED_128C_256H HotPerm Swapper.
    add_executable(test_w151_c_gp_autotuner_pf_rcuhotperm_cpu tests/test_w151_c_gp_autotuner_pf_rcuhotperm_cpu.cpp)
    target_include_directories(test_w151_c_gp_autotuner_pf_rcuhotperm_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w151_c_gp_autotuner_pf_rcuhotperm_cpu PRIVATE cxx_std_20)
    target_link_libraries(test_w151_c_gp_autotuner_pf_rcuhotperm_cpu PRIVATE Threads::Threads)
    target_compile_options(test_w151_c_gp_autotuner_pf_rcuhotperm_cpu PRIVATE
        -Wall -Wextra -Werror -Wpedantic -UNDEBUG
        -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
    target_link_options(test_w151_c_gp_autotuner_pf_rcuhotperm_cpu PRIVATE -fsanitize=address,undefined)
    add_test(NAME test_w151_c_gp_autotuner_pf_rcuhotperm_cpu COMMAND test_w151_c_gp_autotuner_pf_rcuhotperm_cpu)

    # CPU-only: Wave-151-D N113-Z37 Exact Dykstra Polytope Projection + BH/BY-FDR Expert-Drift + STOMP Matrix Profile.
    add_executable(test_w151_d_dykstra_fdr_stomp_cpu tests/test_w151_d_dykstra_fdr_stomp_cpu.cpp)
    target_include_directories(test_w151_d_dykstra_fdr_stomp_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_features(test_w151_d_dykstra_fdr_stomp_cpu PRIVATE cxx_std_20)
    target_compile_options(test_w151_d_dykstra_fdr_stomp_cpu PRIVATE
        -Wall -Wextra -Werror -Wpedantic -UNDEBUG
        -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -O1 -g)
    target_link_options(test_w151_d_dykstra_fdr_stomp_cpu PRIVATE -fsanitize=address,undefined)
    add_test(NAME test_w151_d_dykstra_fdr_stomp_cpu COMMAND test_w151_d_dykstra_fdr_stomp_cpu)

    # CPU-only: native-linux pack / K, 32 clients connect at the same moment.
    add_executable(test_http_listen_burst_cpu tests/test_http_listen_burst_cpu.cpp)
    target_link_libraries(test_http_listen_burst_cpu PRIVATE nefon_core Threads::Threads)
    add_test(NAME test_http_listen_burst_cpu COMMAND test_http_listen_burst_cpu)

    # GPU: native-linux pack / J, old residual kernel against the tail, byte by byte.
    add_executable(test_wide_res_tail_gpu tests/test_wide_res_tail_gpu.cu)
    if(NEFON_USE_HIP)
        set_source_files_properties(tests/test_wide_res_tail_gpu.cu PROPERTIES LANGUAGE HIP)
    endif()
    target_link_libraries(test_wide_res_tail_gpu PRIVATE nefon_core)
    add_test(NAME test_wide_res_tail_gpu COMMAND test_wide_res_tail_gpu)
    set_tests_properties(test_wide_res_tail_gpu PROPERTIES LABELS "gpu")

    # GPU: native-linux pack / L, the LoRA kernels in use today against the tail, byte by byte, and what a target costs.
    add_executable(test_lora_tail_gpu tests/test_lora_tail_gpu.cu)
    if(NEFON_USE_HIP)
        set_source_files_properties(tests/test_lora_tail_gpu.cu PROPERTIES LANGUAGE HIP)
    endif()
    target_link_libraries(test_lora_tail_gpu PRIVATE nefon_core)
    add_test(NAME test_lora_tail_gpu COMMAND test_lora_tail_gpu)
    set_tests_properties(test_lora_tail_gpu PROPERTIES LABELS "gpu")

    add_executable(test_nemochonk_gpu_parity tests/test_nemochonk_gpu_parity.cu)
    target_link_libraries(test_nemochonk_gpu_parity PRIVATE nefon_core)
    add_test(NAME nemochonk_gpu_parity COMMAND test_nemochonk_gpu_parity)
    set_tests_properties(nemochonk_gpu_parity PROPERTIES LABELS "gpu")

    add_executable(test_nemochonk_gpu_bench tests/test_nemochonk_gpu_bench.cu)
    target_link_libraries(test_nemochonk_gpu_bench PRIVATE nefon_core)
    add_test(NAME nemochonk_gpu_bench COMMAND test_nemochonk_gpu_bench)
    set_tests_properties(nemochonk_gpu_bench PROPERTIES LABELS "gpu")

    # A test may only use API that this checkout has. The flags are detected from the
    # headers so the same test files build before and after the change that added
    # the API; checks for a missing feature report SKIP instead of failing.
    file(READ "${CMAKE_CURRENT_SOURCE_DIR}/include/prefix_ring_cache.cuh" _nefon_prefix_ring_cuh)
    if(_nefon_prefix_ring_cuh MATCHES "capture_kv_only_boundary")
        target_compile_definitions(test_prefix_ring_cache PRIVATE NEFON_HAS_KV_ONLY_CAPTURE=1)
    endif()
    if(_nefon_prefix_ring_cuh MATCHES "LeafInfo")
        target_compile_definitions(test_prefix_ring_cache PRIVATE NEFON_HAS_LEAF_INFO=1)
    endif()

    add_executable(test_photon_prefix_capture tests/test_photon_prefix_capture.cu)
    target_link_libraries(test_photon_prefix_capture PRIVATE nefon_core)
    file(READ "${CMAKE_CURRENT_SOURCE_DIR}/include/hyperfold_config.hpp" _nefon_hyperfold_config_hpp)
    if(_nefon_hyperfold_config_hpp MATCHES "prefix_ring_gib")
        target_compile_definitions(test_photon_prefix_capture PRIVATE NEFON_HAS_PREFIX_RING_GIB=1)
    endif()
    if(_nefon_hyperfold_config_hpp MATCHES "photon_front_exact")
        target_compile_definitions(test_photon_prefix_capture PRIVATE NEFON_HAS_PHOTON_FRONT=1)
    endif()
    if(NEFON_TEST_MODEL_DIR)
        add_test(NAME photon_prefix_capture COMMAND test_photon_prefix_capture ${NEFON_TEST_MODEL_DIR})
        set_tests_properties(photon_prefix_capture PROPERTIES LABELS "gpu;model" TIMEOUT 1800)
    endif()
endif()

option(NEFON_BUILD_TESTS "Build MegaSlot GPU primitive parity tests" OFF)
if(NEFON_BUILD_TESTS)
    if(NEFON_USE_HIP)
        set_source_files_properties(tests/test_hip_primitives.cu PROPERTIES LANGUAGE HIP)
    endif()
    add_executable(nefon-test-primitives tests/test_hip_primitives.cu)
    target_link_libraries(nefon-test-primitives PRIVATE nefon_core)
    add_test(NAME hip_primitives COMMAND nefon-test-primitives)
    set_tests_properties(hip_primitives PROPERTIES LABELS "gpu")
endif()
