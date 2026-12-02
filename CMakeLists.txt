cmake_minimum_required(VERSION 3.28)

# The GPU the build is for. MK_GPU is `detect` (the GPU in this machine: its catalogue type
# in src/config/gpu_catalogue.hpp if it has one, else a type the probe generates), `detected`
# (the generated type even for a catalogued card) or the name of a catalogue type, for a GPU
# that is not here. The probe is below, once CUDA is enabled.
set(MK_GPU detect CACHE STRING "The GPU to compile for: a type in src/config/gpu_catalogue.hpp, detect or detected")

project(comptime_megakernel LANGUAGES CXX CUDA)

# The GPU probe: apps/gpu_probe asks the CUDA runtime for device 0 (the one the engine uses,
# under CUDA_VISIBLE_DEVICES) and writes build_gpu.hpp, the header gpu.hpp includes. Compiled
# once with CUDA's try_compile, like gguf_architecture below, and run at every configure, so
# another card is picked up by a reconfigure. CUDA is enabled first because the probe needs
# the toolkit; its architecture is set after, which only has to be before the targets.
set(GEN_DIR ${CMAKE_BINARY_DIR}/generated)
file(MAKE_DIRECTORY ${GEN_DIR})
set(gpu_probe ${CMAKE_BINARY_DIR}/CMakeFiles/gpu_probe)
set(gpu_probe_sources ${CMAKE_SOURCE_DIR}/apps/gpu_probe/main.cu)
foreach(source ${gpu_probe_sources} ${CMAKE_SOURCE_DIR}/src/config/gpu_catalogue.hpp)
  # Also true when the probe does not exist yet.
  if(${source} IS_NEWER_THAN ${gpu_probe})
    try_compile(gpu_probe_built SOURCES ${gpu_probe_sources}
      CMAKE_FLAGS "-DINCLUDE_DIRECTORIES=${CMAKE_SOURCE_DIR}/src"
      CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON NO_CACHE
      OUTPUT_VARIABLE gpu_probe_log COPY_FILE ${gpu_probe})
    if(NOT gpu_probe_built)
      message(FATAL_ERROR "Cannot build gpu_probe:\n${gpu_probe_log}")
    endif()
    break()
  endif()
endforeach()
execute_process(COMMAND ${gpu_probe} ${MK_GPU} ${GEN_DIR}/build_gpu.hpp
  RESULT_VARIABLE gpu_exit OUTPUT_VARIABLE gpu_line ERROR_VARIABLE gpu_error)
if(NOT gpu_exit EQUAL 0)
  string(STRIP "${gpu_error}" gpu_error)
  # A value this configure rejects must not stay in the cache. -D writes it there before this
  # file runs, and CMake flushes the cache even when the configure aborts, so a rejected value
  # left behind is what every later configure of this directory reads back - including one
  # that names no GPU at all and wants the default. The same for MK_N_CTX and MODEL_GGUF below.
  unset(MK_GPU CACHE)
  message(FATAL_ERROR "${gpu_error}\nThe rejected MK_GPU is not left in "
    "${CMAKE_BINARY_DIR}/CMakeCache.txt: reconfigure without it for the default, detect, or "
    "with the type you meant.")
endif()
if(NOT gpu_line MATCHES "^([A-Za-z0-9_]+) ([0-9]+) (.*)\n$")
  message(FATAL_ERROR "gpu_probe printed '${gpu_line}'")
endif()
# The type MK_GPU selects, and its CUDA architecture, the one CUDA compiles for. This
# replaces CMake's own default and any -DCMAKE_CUDA_ARCHITECTURES; gpu.hpp static_asserts it.
set(MK_GPU_TYPE ${CMAKE_MATCH_1})
set(CMAKE_CUDA_ARCHITECTURES ${CMAKE_MATCH_2})
message(STATUS "GPU: ${CMAKE_MATCH_3}")
message(STATUS "MK_GPU: ${MK_GPU}, selects ${MK_GPU_TYPE}, CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)
# Source lines for Nsight Compute. Measured: the SASS and the registers, stack and shared memory
# of the megakernel are identical with and without it (four models), only the object grows.
add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>")
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Debug CACHE STRING "Build type" FORCE)
endif()

# Warnings: interface target so they hit our code only, not googletest.
option(WARNINGS_AS_ERRORS "Treat warnings as errors" OFF)
add_library(project_warnings INTERFACE)
set(WARNING_FLAGS
  -Wall -Wextra -Wpedantic
  -Wshadow -Wconversion -Wsign-conversion
  -Wold-style-cast -Wcast-align -Wnull-dereference
  -Wdouble-promotion -Wformat=2 -Wimplicit-fallthrough
  -Wnon-virtual-dtor -Woverloaded-virtual
)
if(WARNINGS_AS_ERRORS)
  list(APPEND WARNING_FLAGS -Werror)
endif()
# Quoted so the list stays inside the genex.
target_compile_options(project_warnings INTERFACE "$<$<COMPILE_LANGUAGE:CXX>:${WARNING_FLAGS}>")

# libstdc++ bounds/precondition checks in Debug.
add_compile_definitions($<$<AND:$<CONFIG:Debug>,$<COMPILE_LANGUAGE:CXX>>:_GLIBCXX_ASSERTIONS>)

# Sanitizers: global so googletest is instrumented too (mixing causes false positives).
# Host code only; use compute-sanitizer for kernels.
option(ENABLE_SANITIZERS "Build with ASan + UBSan" OFF)
if(ENABLE_SANITIZERS)
  add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-fsanitize=address,undefined;-fno-omit-frame-pointer;-fno-sanitize-recover=all>")
  add_link_options(-fsanitize=address,undefined)
endif()

# The positions the KV cache holds, at most: EngineConfig::n_ctx is the smaller of this and the
# model's context_length. A positive integer that fits the 32 bits of n_ctx.
set(MK_N_CTX 4096 CACHE STRING "The most positions the KV cache holds")
string(LENGTH "${MK_N_CTX}" mk_n_ctx_digits)
if(NOT MK_N_CTX MATCHES "^[1-9][0-9]*$" OR mk_n_ctx_digits GREATER 10
   OR MK_N_CTX GREATER 4294967295)
  # The value, kept because dropping the cache entry below is what empties MK_N_CTX.
  set(rejected "${MK_N_CTX}")
  unset(MK_N_CTX CACHE)  # see MK_GPU above: a rejected value must not outlive this configure
  message(FATAL_ERROR "MK_N_CTX=${rejected} is not a positive integer below 2^32: it is the "
    "most positions the KV cache holds")
endif()
message(STATUS "MK_N_CTX: ${MK_N_CTX}")

# A generated header has no compile command, so clangd guesses one and cannot find
# model_types.hpp. This tells it where to look when such a header is opened in an editor.
file(WRITE ${GEN_DIR}/.clangd
  "CompileFlags:\n  Add: [-std=c++${CMAKE_CXX_STANDARD}, -I${CMAKE_SOURCE_DIR}/src]\n")

# xxHash, header-only: the repo root has no CMakeLists.txt, so this only downloads it.
include(FetchContent)
FetchContent_Declare(
  xxhash
  GIT_REPOSITORY https://github.com/Cyan4973/xxHash.git
  GIT_TAG        v0.8.4
  GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(xxhash)
add_library(xxhash INTERFACE)
# SYSTEM: our warning flags are not meant for a C header.
target_include_directories(xxhash SYSTEM INTERFACE ${xxhash_SOURCE_DIR})
target_compile_definitions(xxhash INTERFACE XXH_INLINE_ALL)

# One CMakeLists.txt: CMake tracks a target's file-level dependency on the generated
# model.hpp only within the directory that generates it.
# src/ is the one include root: every project include is written relative to it.
add_library(gguf_header
  src/gguf/reader.cpp
  src/gguf/emitter.cpp
)
target_include_directories(gguf_header PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(gguf_header PRIVATE project_warnings xxhash)

add_executable(gguf2hpp apps/gguf2hpp/main.cpp)
target_link_libraries(gguf2hpp PRIVATE gguf_header project_warnings)

# What the configure runs to read general.architecture. A target too, so the build compiles
# it with the warnings and ctest runs it.
add_executable(gguf_architecture apps/gguf_architecture/main.cpp)
target_link_libraries(gguf_architecture PRIVATE gguf_header project_warnings)

# The probe the configure runs, built as a target too: ctest checks its messages. Its
# header goes to a file of its own, not the build's.
add_executable(gpu_probe apps/gpu_probe/main.cu)
target_include_directories(gpu_probe PRIVATE ${CMAKE_SOURCE_DIR}/src)
set(gpu_probe_header ${CMAKE_BINARY_DIR}/gpu_probe_test.hpp)

# --- engine ---
# main.cpp includes the generated model.hpp, so there is no engine without a model.
set(MODEL_GGUF "" CACHE FILEPATH "GGUF to compile the engine for")
if(MODEL_GGUF)
  add_custom_command(
    OUTPUT  ${GEN_DIR}/model.hpp
    COMMAND ${CMAKE_COMMAND} -E make_directory ${GEN_DIR}
    COMMAND gguf2hpp ${MODEL_GGUF} ${GEN_DIR}/model.hpp
    DEPENDS gguf2hpp ${MODEL_GGUF}
    COMMENT "Generating model.hpp from ${MODEL_GGUF}"
  )
  # The device side: upload and kernels. nvcc compiles it as C++20.
  add_library(weights STATIC src/weights/weights.cu ${GEN_DIR}/model.hpp)
  # src: the generated header includes model/model_types.hpp from there.
  target_include_directories(weights PUBLIC ${GEN_DIR} ${CMAKE_SOURCE_DIR}/src)
  # gpu.hpp's BuildGpu: everything that includes it links weights.
  target_compile_definitions(weights PUBLIC MK_GPU=${MK_GPU_TYPE})
  # config.hpp's EngineConfig::n_ctx.
  target_compile_definitions(weights PUBLIC MK_N_CTX=${MK_N_CTX})

  add_executable(engine apps/engine/main.cpp ${GEN_DIR}/model.hpp)
  # gguf_header: the engine checks its file with the reader's own parse() and hash.
  target_link_libraries(engine PRIVATE weights gguf_header project_warnings)
  # The file `engine` loads when run without an argument.
  target_compile_definitions(engine PRIVATE MODEL_GGUF="${MODEL_GGUF}")

  # The decoder is written per architecture, and model.hpp does not exist yet at configure
  # time. So the project's own reader reads general.architecture here: gguf_architecture,
  # compiled from the reader's sources at the first configure and again when they change.
  set(arch_probe ${CMAKE_BINARY_DIR}/CMakeFiles/gguf_architecture)
  set(arch_probe_sources ${CMAKE_SOURCE_DIR}/apps/gguf_architecture/main.cpp
    ${CMAKE_SOURCE_DIR}/src/gguf/reader.cpp)
  foreach(source ${arch_probe_sources} ${CMAKE_SOURCE_DIR}/src/gguf/reader.hpp)
    # Also true when the probe does not exist yet.
    if(${source} IS_NEWER_THAN ${arch_probe})
      try_compile(arch_probe_built SOURCES ${arch_probe_sources}
        CMAKE_FLAGS "-DINCLUDE_DIRECTORIES=${CMAKE_SOURCE_DIR}/src;${xxhash_SOURCE_DIR}"
        COMPILE_DEFINITIONS -DXXH_INLINE_ALL
        CXX_STANDARD 23 CXX_STANDARD_REQUIRED ON NO_CACHE
        OUTPUT_VARIABLE arch_probe_log COPY_FILE ${arch_probe})
      if(NOT arch_probe_built)
        message(FATAL_ERROR "Cannot build gguf_architecture:\n${arch_probe_log}")
      endif()
      break()
    endif()
  endforeach()
  execute_process(COMMAND ${arch_probe} ${MODEL_GGUF} RESULT_VARIABLE arch_exit
    OUTPUT_VARIABLE MODEL_ARCH ERROR_VARIABLE arch_error)
  if(NOT arch_exit EQUAL 0)
    unset(MODEL_GGUF CACHE)  # see MK_GPU above: a rejected value must not outlive this configure
    message(FATAL_ERROR "MODEL_GGUF: ${arch_error}")
  endif()
  message(STATUS "MODEL_GGUF architecture: '${MODEL_ARCH}'")

  # An architecture has a decoder exactly when src/arch/<architecture>.hpp exists; that header
  # names its model type ArchModel. Globbed so that adding or removing one reconfigures.
  file(GLOB arch_headers CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/src/arch/*.hpp)
  set(arch_header "")
  # The value comes from the file: it becomes part of a path only when it is a plain name.
  if(MODEL_ARCH MATCHES "^[a-z0-9_]+$")
    set(arch_header ${CMAKE_SOURCE_DIR}/src/arch/${MODEL_ARCH}.hpp)
    if(NOT arch_header IN_LIST arch_headers)
      set(arch_header "")
    endif()
  endif()

  if(arch_header)
    # The reference forward pass and the megakernel, and the tool that checks the first
    # against llama.cpp's dumps and the second against the first.
    add_library(forward_pass STATIC src/reference/forward.cu src/megakernel/megakernel.cu
      ${GEN_DIR}/model.hpp)
    target_link_libraries(forward_pass PUBLIC weights)
    # config/build.hpp's BuildModel.
    target_compile_definitions(forward_pass PUBLIC MK_ARCH_HEADER="arch/${MODEL_ARCH}.hpp")

    # The engine decodes through the megakernel when its model has a forward pass.
    target_link_libraries(engine PRIVATE forward_pass)
    target_compile_definitions(engine PRIVATE MK_ENGINE_DECODES)

    add_executable(forward apps/forward/main.cpp)
    target_link_libraries(forward PRIVATE forward_pass gguf_header project_warnings)
    target_compile_definitions(forward PRIVATE MODEL_GGUF="${MODEL_GGUF}")

    # The cost model's floor and prediction for this build, which the perf gate prints next to
    # its measurement. Host code only: it links no CUDA and runs nothing on a GPU.
    add_executable(cost apps/cost/main.cpp ${GEN_DIR}/model.hpp)
    target_include_directories(cost PRIVATE ${GEN_DIR} ${CMAKE_SOURCE_DIR}/src)
    target_compile_definitions(cost PRIVATE MK_GPU=${MK_GPU_TYPE} MK_N_CTX=${MK_N_CTX}
      MK_ARCH_HEADER="arch/${MODEL_ARCH}.hpp")
    target_link_libraries(cost PRIVATE project_warnings)
  else()
    message(STATUS "No forward pass for this architecture: only the engine is built")
  endif()
else()
  message(WARNING "MODEL_GGUF not set: the engine target is not built")
endif()

# --- tests ---
include(FetchContent)
FetchContent_Declare(
  googletest
  GIT_REPOSITORY https://github.com/google/googletest.git
  GIT_TAG        v1.17.0
)
FetchContent_MakeAvailable(googletest)

enable_testing()
include(GoogleTest)

add_executable(smoke_test tests/smoke_test.cpp)
target_link_libraries(smoke_test PRIVATE GTest::gtest_main project_warnings)
gtest_discover_tests(smoke_test)

# The engine's host-only code: the checksum, BF16, the comparison metrics, the position
# count, the megakernel's schedule, effect proofs and phase declarations, and the model
# concept. No GPU and no model.
add_executable(host_test tests/weights/checksum_test.cpp tests/base/numeric_test.cpp
  tests/reference/compare_test.cpp tests/reference/trace_test.cpp tests/reference/rope_test.cpp
  tests/decode/positions_test.cpp tests/megakernel/schedule_test.cpp
  tests/megakernel/effects_test.cpp tests/megakernel/phases_test.cpp
  tests/megakernel/cost_test.cpp tests/megakernel/delta_net_test.cpp
  tests/config/model_spec_test.cpp tests/config/gpu_catalogue_test.cpp
  tests/config/weight_format_test.cpp)
target_include_directories(host_test PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(host_test PRIVATE GTest::gtest_main project_warnings)
# config.hpp names a BuildGpu: model_spec_test derives configurations from test models.
target_include_directories(host_test PRIVATE ${GEN_DIR})
target_compile_definitions(host_test PRIVATE MK_GPU=${MK_GPU_TYPE})
target_compile_definitions(host_test PRIVATE MK_N_CTX=${MK_N_CTX})
gtest_discover_tests(host_test)

# Each weight format's row kernel on the GPU against its weight(), and its read rate. Every
# build compiles it, so nvcc proves each format's device code with no model and no GPU; only a
# build for a model, where the tests that need a GPU are, runs it.
add_executable(formats_device_test tests/config/formats_device_test.cu)
target_include_directories(formats_device_test PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(formats_device_test PRIVATE GTest::gtest_main)

# effects.hpp's proofs refuse a bad schedule at compile time, with a message that names the
# violated fact: each of these files must fail to compile with it.
set(neg ${CMAKE_SOURCE_DIR}/tests/megakernel/neg)
add_test(NAME effects.refuses_a_flow_hazard_in_a_phase COMMAND ${CMAKE_CXX_COMPILER} -std=c++20
  -fsyntax-only -I${CMAKE_SOURCE_DIR}/src ${neg}/flow.cpp)
set_tests_properties(effects.refuses_a_flow_hazard_in_a_phase PROPERTIES PASS_REGULAR_EXPRESSION
  "invalid fusion \\(flow\\): in one phase, op OpB reads buffer Buf")
add_test(NAME effects.refuses_a_write_from_every_block COMMAND ${CMAKE_CXX_COMPILER} -std=c++20
  -fsyntax-only -I${CMAKE_SOURCE_DIR}/src ${neg}/write_all.cpp)
set_tests_properties(effects.refuses_a_write_from_every_block PROPERTIES PASS_REGULAR_EXPRESSION
  "invalid op: every block writes all of device buffer Buf")
add_test(NAME effects.refuses_a_read_before_any_write COMMAND ${CMAKE_CXX_COMPILER} -std=c++20
  -fsyntax-only -I${CMAKE_SOURCE_DIR}/src ${neg}/read_before_write.cpp)
set_tests_properties(effects.refuses_a_read_before_any_write PROPERTIES PASS_REGULAR_EXPRESSION
  "ill-ordered schedule: op OpB reads buffer Buf")
# Two ops that need blocks of different sizes: the instantiation names both, then the message.
add_test(NAME effects.refuses_ops_that_need_different_threads COMMAND ${CMAKE_CXX_COMPILER}
  -std=c++20 -fsyntax-only -I${CMAKE_SOURCE_DIR}/src ${neg}/threads.cpp)
set_tests_properties(effects.refuses_ops_that_need_different_threads PROPERTIES
  PASS_REGULAR_EXPRESSION
  "ThreadsAgree<Attention, Reduce512, true>.*ops OpA and OpB each need a block of another number of threads")
# A gated delta net's state is updated in place by rows: a reader of all of it in the same phase
# fails, naming the state. config.hpp names a BuildGpu, as for host_test.
add_test(NAME effects.refuses_a_reader_of_the_recurrent_state_in_its_update COMMAND
  ${CMAKE_CXX_COMPILER} -std=c++20 -fsyntax-only -I${CMAKE_SOURCE_DIR}/src -I${GEN_DIR}
  -DMK_GPU=${MK_GPU_TYPE} -DMK_N_CTX=${MK_N_CTX} ${neg}/state_reader.cpp)
set_tests_properties(effects.refuses_a_reader_of_the_recurrent_state_in_its_update PROPERTIES
  PASS_REGULAR_EXPRESSION "Hazard::Anti, [^\n]*buf::SsmState<.*invalid fusion \\(anti\\)")
# The megakernel's grid refuses a model and GPU that no blocks per SM can run, naming the limit.
# config.hpp names a BuildGpu, as for host_test.
add_test(NAME grid.names_the_limit_that_leaves_no_blocks_per_sm COMMAND ${CMAKE_CXX_COMPILER}
  -std=c++20 -fsyntax-only -I${CMAKE_SOURCE_DIR}/src -I${GEN_DIR} -DMK_GPU=${MK_GPU_TYPE}
  -DMK_N_CTX=${MK_N_CTX} ${neg}/one_sm.cpp)
set_tests_properties(grid.names_the_limit_that_leaves_no_blocks_per_sm PROPERTIES
  PASS_REGULAR_EXPRESSION "every KV head a block do not fit in the shared memory of one SM")
# A step past 48 KB takes dynamic shared memory, up to what a block may opt in to on its GPU.
add_test(NAME grid.names_the_shared_memory_a_block_may_opt_in_to COMMAND ${CMAKE_CXX_COMPILER}
  -std=c++20 -fsyntax-only -I${CMAKE_SOURCE_DIR}/src -I${GEN_DIR} -DMK_GPU=${MK_GPU_TYPE}
  -DMK_N_CTX=${MK_N_CTX} ${neg}/opt_in.cpp)
set_tests_properties(grid.names_the_shared_memory_a_block_may_opt_in_to PROPERTIES
  PASS_REGULAR_EXPRESSION
  "a block needs more shared memory than it may opt in to, the GPU's max_dynamic_shared_bytes")
# arch/qwen35.hpp over a made-up model.hpp: it compiles, and each fact it proves, broken, fails
# with the message that names the tensor or the key. The made-up header comes before GEN_DIR,
# which holds the build's own model.hpp in a build for a model.
set(qwen35_compile ${CMAKE_CXX_COMPILER} -std=c++20 -fsyntax-only
  -I${CMAKE_SOURCE_DIR}/tests/arch/neg -I${CMAKE_SOURCE_DIR}/src -I${GEN_DIR}
  -DMK_GPU=${MK_GPU_TYPE} -DMK_N_CTX=${MK_N_CTX} ${CMAKE_SOURCE_DIR}/tests/arch/neg/qwen35.cpp)
add_test(NAME arch.qwen35_proves_a_made_up_model COMMAND ${qwen35_compile})
add_test(NAME arch.qwen35_names_a_tensor_of_the_wrong_shape
  COMMAND ${qwen35_compile} -DQWEN35_QKV_ROWS=255)
set_tests_properties(arch.qwen35_names_a_tensor_of_the_wrong_shape PROPERTIES
  PASS_REGULAR_EXPRESSION "DeltaNetLayersHold<.*attn_qkv.weight is not a matrix")
add_test(NAME arch.qwen35_names_a_tensor_of_the_other_kind
  COMMAND ${qwen35_compile} -DQWEN35_ATTENTION_IN_DELTA_NET)
set_tests_properties(arch.qwen35_names_a_tensor_of_the_other_kind PROPERTIES
  PASS_REGULAR_EXPRESSION "a gated delta-net layer has a tensor of attention: attn_q")
add_test(NAME arch.qwen35_refuses_kinds_against_the_attention_interval
  COMMAND ${qwen35_compile} -DQWEN35_INTERVAL)
set_tests_properties(arch.qwen35_refuses_kinds_against_the_attention_interval PROPERTIES
  PASS_REGULAR_EXPRESSION "tensors make it a gated delta net where full_attention_interval makes it attention")
# A tensor whose dtype has no format stops the build at the registry, which names the dtype in
# its instantiation; the architecture's assertion then names the tensor.
add_test(NAME formats.refuses_a_dtype_with_no_format COMMAND ${CMAKE_CXX_COMPILER} -std=c++20
  -fsyntax-only -I${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests/config/neg/unregistered_format.cpp)
set_tests_properties(formats.refuses_a_dtype_with_no_format PROPERTIES PASS_REGULAR_EXPRESSION
  "no weight format is registered for this GGUF dtype.*Q3_K.*attn_q.weight: no weight format")

# The device side, on the model the engine is built for. Needs a GPU.
if(MODEL_GGUF)
  add_executable(weights_test tests/weights/weights_test.cpp)
  target_link_libraries(weights_test PRIVATE weights gguf_header GTest::gtest_main project_warnings)
  target_compile_definitions(weights_test PRIVATE MODEL_GGUF="${MODEL_GGUF}")
  gtest_discover_tests(weights_test)
  gtest_discover_tests(formats_device_test)
endif()

# What one model file is expected to produce: a fixture set, tests/data/models/<name>/, whose
# header_hash.txt names the file by the header hash model.hpp carries and every run checks.
# The tests that read stored values exist only for a model that has one.
if(TARGET forward)
  execute_process(COMMAND ${arch_probe} --header-hash ${MODEL_GGUF}
    OUTPUT_VARIABLE model_hash COMMAND_ERROR_IS_FATAL ANY)
  set(fixtures "")
  file(GLOB fixture_keys CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/tests/data/models/*/header_hash.txt)
  foreach(key ${fixture_keys})
    file(STRINGS ${key} key_hash)
    string(LENGTH "${key_hash}" key_length)
    # Checked, so that a mistyped key is an error and not a fixture set no build ever finds.
    if(NOT key_hash MATCHES "^0x[0-9a-f]+$" OR NOT key_length EQUAL 18)
      message(FATAL_ERROR "${key}: not a header hash, 0x and 16 lowercase hex digits")
    endif()
    if(key_hash STREQUAL model_hash)
      if(fixtures)
        message(FATAL_ERROR "${key} and ${fixtures}: two fixture sets name ${model_hash}")
      endif()
      get_filename_component(fixtures ${key} DIRECTORY)
      set(fixtures_hash ${key_hash})
    endif()
  endforeach()
  if(NOT fixtures)
    message(STATUS "No test fixtures name header hash ${model_hash}: the tests that compare "
      "with this model's stored values are not added (tests/data/models/README.md)")
  endif()
endif()

# The megakernel against the reference pass, phase by phase. Needs the model and a GPU, and no
# stored value: every model with a decoder gets these.
if(TARGET forward)
  # Token IDs belong to a model's tokenizer, and this build has none. A fixture set holds
  # llama.cpp's IDs for the planets prompt; any other model decodes 14 of its own normal
  # tokens, which the reader picks from the file.
  if(fixtures)
    set(prompt_tokens ${fixtures}/planets/tokens.txt)
  else()
    execute_process(COMMAND ${arch_probe} --tokens ${MODEL_GGUF}
      OUTPUT_VARIABLE model_tokens COMMAND_ERROR_IS_FATAL ANY)
    set(prompt_tokens ${GEN_DIR}/model_tokens.txt)
    file(WRITE ${prompt_tokens} "${model_tokens}\n")
    message(STATUS "Tests decode the model's own token IDs: ${prompt_tokens}")
  endif()
  # A count whose positions wrap in size_t is refused, and one past SIZE_MAX does not parse.
  add_test(NAME engine.refuses_a_count_that_wraps
    COMMAND engine --tokens ${prompt_tokens} --generate 18446744073709551613)
  set_tests_properties(engine.refuses_a_count_that_wraps PROPERTIES PASS_REGULAR_EXPRESSION
    "positions are more than the [0-9]+ this build's KV cache holds")
  add_test(NAME engine.refuses_a_count_past_size_max
    COMMAND engine --tokens ${prompt_tokens} --generate 99999999999999999999999)
  set_tests_properties(engine.refuses_a_count_past_size_max PROPERTIES PASS_REGULAR_EXPRESSION
    "^usage: engine")
  add_test(NAME megakernel.each_phase_matches_reference
    COMMAND forward --megakernel --check ${prompt_tokens})
  # Enough positions for an attention warp to sum more than one: with the default grid, any
  # count above 128.
  add_test(NAME megakernel.matches_reference_at_333_positions
    COMMAND forward --megakernel --check --generate 320 ${prompt_tokens})
  # 10,000 megakernel steps. A hang fails at the timeout instead of blocking the suite.
  add_executable(megakernel_test tests/megakernel/watchdog_test.cpp)
  target_link_libraries(megakernel_test PRIVATE forward_pass gguf_header GTest::gtest_main
    project_warnings)
  # The test moves the barrier count on the device with cudaMemcpy.
  target_include_directories(megakernel_test SYSTEM PRIVATE
    ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
  target_compile_definitions(megakernel_test PRIVATE MODEL_GGUF="${MODEL_GGUF}")
  # Each step streams the weights, so the time grows with the file: 120 s, and 120 more for each
  # whole GB. Measured: Qwen3-0.6B BF16 (1.5 GB) 27 s, Qwen3.5-9B Q4_K_M (5.7 GB) 356 s.
  file(SIZE ${MODEL_GGUF} model_bytes)
  math(EXPR watchdog_timeout "120 * (1 + ${model_bytes} / 1000000000)")
  gtest_discover_tests(megakernel_test PROPERTIES TIMEOUT ${watchdog_timeout})
endif()

if(fixtures)
  message(STATUS "Test fixtures for this model: ${fixtures}")
  # The engine prints the header hash it was built for and stops at the device check. A
  # fixture set bound to another model fails here, by name, and no test reads its values.
  add_test(NAME fixtures.belong_to_the_model COMMAND engine)
  set_tests_properties(fixtures.belong_to_the_model PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES="
    PASS_REGULAR_EXPRESSION "header hash ${fixtures_hash}\\)" FIXTURES_SETUP model_fixtures)

  # The engine itself generates llama.cpp's first tokens for the committed prompt.
  file(READ ${fixtures}/planets/greedy.txt greedy)
  string(REGEX MATCHALL "[0-9]+" greedy "${greedy}")
  list(SUBLIST greedy 0 8 greedy)
  list(JOIN greedy ", " greedy)
  add_test(NAME engine.generates_the_reference_tokens
    COMMAND engine --tokens ${prompt_tokens} --generate 8)
  set_tests_properties(engine.generates_the_reference_tokens PROPERTIES
    PASS_REGULAR_EXPRESSION "generated: \\[${greedy}\\]" FIXTURES_REQUIRED model_fixtures)

  # The forward pass against llama.cpp's dump of the committed prompt. The dump is not in the
  # repo: tools/reference/run.sh writes it to a cache, and without it there is no test.
  file(STRINGS ${CMAKE_SOURCE_DIR}/tools/reference/build.sh llama_tag REGEX "^LLAMA_TAG=")
  string(REPLACE "LLAMA_TAG=" "" llama_tag "${llama_tag}")
  if(DEFINED ENV{XDG_CACHE_HOME})
    set(cache_home $ENV{XDG_CACHE_HOME})
  else()
    set(cache_home $ENV{HOME}/.cache)
  endif()
  get_filename_component(fixtures_name ${fixtures} NAME)
  set(REFERENCE_DUMP ${cache_home}/megakernel/reference/${llama_tag}/${fixtures_name}/planets)
  if(EXISTS ${REFERENCE_DUMP}/manifest.json)
    add_test(NAME forward.each_op_matches_llama
      COMMAND forward --compare ${REFERENCE_DUMP} --per-op ${prompt_tokens})
    add_test(NAME forward.exact_stays_close_to_llama
      COMMAND forward --compare ${REFERENCE_DUMP} ${prompt_tokens})
    set_tests_properties(forward.each_op_matches_llama forward.exact_stays_close_to_llama
      PROPERTIES FIXTURES_REQUIRED model_fixtures)
  else()
    message(STATUS "No llama.cpp dump at ${REFERENCE_DUMP}: the forward tests are not added")
  endif()
endif()

set(TOY_GGUF ${CMAKE_SOURCE_DIR}/tests/data/toy.gguf)
set(QWEN_GGUF ${CMAKE_SOURCE_DIR}/models/Qwen_Qwen3-0.6B-bf16.gguf)

# The probe the configure runs prints the architecture and nothing else. ctest ends the
# output it matches with a newline.
add_test(NAME gguf_architecture.prints_toy COMMAND gguf_architecture ${TOY_GGUF})
set_tests_properties(gguf_architecture.prints_toy PROPERTIES PASS_REGULAR_EXPRESSION "^toy\n?$")
# With --header-hash it prints the hash gguf2hpp writes to toy.hpp, which keys test fixtures.
add_test(NAME gguf_architecture.prints_the_header_hash
  COMMAND gguf_architecture --header-hash ${TOY_GGUF})
set_tests_properties(gguf_architecture.prints_the_header_hash PROPERTIES
  PASS_REGULAR_EXPRESSION "^0x2a6d1ca21af41e12\n?$")
# With --tokens it prints the prompt a model with no fixture set decodes: 14 IDs spread over
# vocab.gguf's normal tokens, 1 to 18 (make_test_gguf.py), none past token_embd.weight's rows.
add_test(NAME gguf_architecture.prints_normal_tokens_inside_the_vocabulary
  COMMAND gguf_architecture --tokens ${CMAKE_SOURCE_DIR}/tests/data/vocab.gguf)
set_tests_properties(gguf_architecture.prints_normal_tokens_inside_the_vocabulary PROPERTIES
  PASS_REGULAR_EXPRESSION "^\\[1, 2, 3, 4, 6, 7, 8, 10, 11, 12, 13, 15, 16, 17\\]\n?$")
add_test(NAME gguf_architecture.refuses_tokens_without_a_vocabulary
  COMMAND gguf_architecture --tokens ${TOY_GGUF})
set_tests_properties(gguf_architecture.refuses_tokens_without_a_vocabulary PROPERTIES
  PASS_REGULAR_EXPRESSION "no matrix token_embd.weight, so no vocabulary")

# A GPU named with MK_GPU is not asked about; a name it does not know, or no device, is one
# message that names -DMK_GPU=<type> and lists the catalogue.
add_test(NAME gpu_probe.names_a_gpu_that_is_not_here COMMAND gpu_probe Rtx5070 ${gpu_probe_header})
set_tests_properties(gpu_probe.names_a_gpu_that_is_not_here PROPERTIES
  PASS_REGULAR_EXPRESSION "^Rtx5070 120 RTX 5070, named by MK_GPU\n?$")
add_test(NAME gpu_probe.refuses_an_unknown_gpu COMMAND gpu_probe Rtx9999 ${gpu_probe_header})
set_tests_properties(gpu_probe.refuses_an_unknown_gpu PROPERTIES PASS_REGULAR_EXPRESSION
  "MK_GPU=Rtx9999 is not a GPU this build knows.*one of: Rtx4070TiSuper, Rtx5070")
# A name that starts the one way it does gets the type it probably meant; a name that fits two
# types gets no guess.
add_test(NAME gpu_probe.names_the_type_a_typo_means COMMAND gpu_probe Rtx4070ti ${gpu_probe_header})
set_tests_properties(gpu_probe.names_the_type_a_typo_means PROPERTIES PASS_REGULAR_EXPRESSION
  "Did you mean -DMK_GPU=Rtx4070TiSuper")
add_test(NAME gpu_probe.guesses_nothing_when_two_types_fit COMMAND gpu_probe Rtx ${gpu_probe_header})
set_tests_properties(gpu_probe.guesses_nothing_when_two_types_fit PROPERTIES
  PASS_REGULAR_EXPRESSION "MK_GPU=Rtx is not a GPU this build knows"
  FAIL_REGULAR_EXPRESSION "Did you mean")
add_test(NAME gpu_probe.no_device_is_one_message COMMAND gpu_probe detect ${gpu_probe_header})
set_tests_properties(gpu_probe.no_device_is_one_message PROPERTIES
  ENVIRONMENT "CUDA_VISIBLE_DEVICES=" PASS_REGULAR_EXPRESSION
  "no usable CUDA device.*-DMK_GPU=<type>, one of: Rtx4070TiSuper, Rtx5070")

add_executable(reader_test tests/gguf/reader_test.cpp tests/gguf/emitter_test.cpp)
target_link_libraries(reader_test PRIVATE gguf_header GTest::gtest_main project_warnings)
target_compile_definitions(reader_test PRIVATE
  TOY_GGUF="${TOY_GGUF}"
  QWEN_GGUF="${QWEN_GGUF}")
gtest_discover_tests(reader_test)

# Milestone 7: emitter_test includes the header gguf2hpp generates from toy.gguf.
add_custom_command(
  OUTPUT  ${GEN_DIR}/toy.hpp
  COMMAND ${CMAKE_COMMAND} -E make_directory ${GEN_DIR}
  COMMAND gguf2hpp ${TOY_GGUF} ${GEN_DIR}/toy.hpp
  DEPENDS gguf2hpp ${TOY_GGUF}
)
target_sources(reader_test PRIVATE ${GEN_DIR}/toy.hpp)
# src: the generated header includes model/model_types.hpp from there.
target_include_directories(reader_test PRIVATE ${GEN_DIR} ${CMAKE_SOURCE_DIR}/src)

# The real model is not in the repo. When it is there at configure time, emitter_test also
# checks its header, which has layers; toy.gguf has none. The test looks for qwen.hpp itself.
if(EXISTS ${QWEN_GGUF})
  add_custom_command(
    OUTPUT  ${GEN_DIR}/qwen.hpp
    COMMAND ${CMAKE_COMMAND} -E make_directory ${GEN_DIR}
    COMMAND gguf2hpp ${QWEN_GGUF} ${GEN_DIR}/qwen.hpp
    DEPENDS gguf2hpp ${QWEN_GGUF}
  )
  target_sources(reader_test PRIVATE ${GEN_DIR}/qwen.hpp)
endif()
