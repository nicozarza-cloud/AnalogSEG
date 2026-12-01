cmake_minimum_required(VERSION 3.18)
project(AnalogSEG LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(OFX_DIR ${CMAKE_SOURCE_DIR}/external/openfx-resolve)
file(GLOB OFX_SUPPORT_SRC ${OFX_DIR}/Support/Library/ofxs*.cpp)
list(FILTER OFX_SUPPORT_SRC EXCLUDE REGEX "HWNDInteract")

add_library(ofxsupport STATIC ${OFX_SUPPORT_SRC})
target_include_directories(ofxsupport PUBLIC ${OFX_DIR}/include ${OFX_DIR}/Support/include)

if(APPLE)
  if(NOT CMAKE_OSX_ARCHITECTURES)
    set(CMAKE_OSX_ARCHITECTURES arm64)
  endif()
  set(CMAKE_OSX_DEPLOYMENT_TARGET 13.0 CACHE STRING "Metal 3 (gpuAddress)")
  set(OFX_ARCH_DIR MacOS)
else()
  set(OFX_ARCH_DIR Linux-x86-64)
endif()

# Build an .ofx.bundle from a target. Output: build/<name>.ofx.bundle/Contents/<arch>/<name>.ofx
function(add_ofx_bundle target bundle_name)
  set_target_properties(${target} PROPERTIES
    PREFIX "" SUFFIX ".ofx" OUTPUT_NAME ${bundle_name}
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/${bundle_name}.ofx.bundle/Contents/${OFX_ARCH_DIR})
  target_link_libraries(${target} PRIVATE ofxsupport)
  if(NOT APPLE)
    target_link_options(${target} PRIVATE -Wl,--no-undefined)
  endif()
endfunction()

# Phase 0 diagnostic plugin
add_library(AnalogSEGSpike MODULE src/ofx/spike.cpp)
target_link_libraries(AnalogSEGSpike PRIVATE pthread)
add_ofx_bundle(AnalogSEGSpike AnalogSEGSpike)

# ---------------------------------------------------------------- core
add_library(segcore STATIC src/cpu/render_cpu.cpp src/cpu/temporal.cpp src/cpu/custom_map.cpp external/tinyexr/miniz.c)
target_include_directories(segcore PUBLIC src/core src/cpu)
target_include_directories(segcore PRIVATE external/stb external/tinyexr)
set_source_files_properties(src/cpu/custom_map.cpp external/tinyexr/miniz.c PROPERTIES COMPILE_OPTIONS "-w")
target_link_libraries(segcore PUBLIC pthread)

# ---------------------------------------------------------------- tests
enable_testing()
find_program(PROJECT_PYTHON NAMES python3 HINTS ${CMAKE_SOURCE_DIR}/.venv/bin NO_DEFAULT_PATH)
if(NOT PROJECT_PYTHON)
  find_program(PROJECT_PYTHON python3)
endif()
set(GOLDEN_DIR ${CMAKE_BINARY_DIR}/golden)
add_custom_target(golden
  COMMAND ${PROJECT_PYTHON} ${CMAKE_SOURCE_DIR}/tests/make_golden.py ${GOLDEN_DIR}
  COMMENT "Rendering DCTL golden frames")
add_executable(test_core tests/test_core.cpp)
target_include_directories(test_core PRIVATE tests)
target_link_libraries(test_core PRIVATE segcore)
add_test(NAME core_vs_golden COMMAND test_core ${GOLDEN_DIR} ${CMAKE_SOURCE_DIR}/tests/cases.txt)

# ---------------------------------------------------------------- plugin
add_library(AnalogSEG MODULE src/ofx/plugin.cpp)
target_link_libraries(AnalogSEG PRIVATE segcore)
add_ofx_bundle(AnalogSEG AnalogSEG)
add_executable(bench_cpu tests/bench_cpu.cpp)
target_link_libraries(bench_cpu PRIVATE segcore)
add_executable(test_temporal tests/test_temporal.cpp)
target_link_libraries(test_temporal PRIVATE segcore)
add_test(NAME temporal COMMAND test_temporal)
add_executable(dump_custom tests/dump_custom.cpp)
target_link_libraries(dump_custom PRIVATE segcore)
add_test(NAME custom_map_vs_python COMMAND ${PROJECT_PYTHON} ${CMAKE_SOURCE_DIR}/tests/test_custom_map.py
         $<TARGET_FILE:dump_custom> ${CMAKE_BINARY_DIR}/custom_map_test)

# ---------------------------------------------------------------- CUDA (Linux)
# Static runtime, so the bundle needs only the NVIDIA driver. 12.x keeps
# compatibility with older drivers than CUDA 13 would.
if(NOT APPLE)
  if(NOT CMAKE_CUDA_COMPILER AND EXISTS /usr/local/cuda-12.9/bin/nvcc)
    set(CMAKE_CUDA_COMPILER /usr/local/cuda-12.9/bin/nvcc)
  endif()
  include(CheckLanguage)
  check_language(CUDA)
endif()
if(CMAKE_CUDA_COMPILER)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75-real 86-real 89-real 120)
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  add_library(segcuda STATIC src/cuda/render_cuda.cu src/cuda/temporal_cuda.cu)
  target_include_directories(segcuda PUBLIC src/core src/cpu src/cuda)
  set_target_properties(segcuda PROPERTIES CUDA_RUNTIME_LIBRARY Static POSITION_INDEPENDENT_CODE ON)
  target_link_libraries(segcuda PUBLIC CUDA::cudart_static)
  target_compile_definitions(AnalogSEG PRIVATE SEG_WITH_CUDA=1)
  target_link_libraries(AnalogSEG PRIVATE segcuda)
  add_executable(test_cuda tests/test_cuda.cpp)
  target_include_directories(test_cuda PRIVATE tests)
  target_link_libraries(test_cuda PRIVATE segcore segcuda)
  add_test(NAME cuda_vs_cpu COMMAND test_cuda)
  add_executable(test_temporal_cuda tests/test_temporal_cuda.cpp)
  target_link_libraries(test_temporal_cuda PRIVATE segcore segcuda)
  add_test(NAME temporal_cuda_vs_cpu COMMAND test_temporal_cuda)
  message(STATUS "AnalogSEG: CUDA renderer enabled (${CMAKE_CUDA_COMPILER})")
endif()

# ---------------------------------------------------------------- Metal (macOS)
# The MSL source is the portable core + kernels concatenated into a string
# (compiled at runtime by the host's device, like Resolve's sample).
set(SEG_METAL_SOURCES
  ${CMAKE_SOURCE_DIR}/src/core/seg_params.h
  ${CMAKE_SOURCE_DIR}/src/core/seg_math.h
  ${CMAKE_SOURCE_DIR}/src/core/temporal_math.h
  ${CMAKE_SOURCE_DIR}/src/metal/seg_metal_args.h
  ${CMAKE_SOURCE_DIR}/src/metal/seg_kernels.metal)
set(SEG_METAL_GEN ${CMAKE_BINARY_DIR}/generated)
string(REPLACE ";" "|" SEG_METAL_SOURCES_ARG "${SEG_METAL_SOURCES}")
add_custom_command(
  OUTPUT ${SEG_METAL_GEN}/seg_metal_source.h ${SEG_METAL_GEN}/seg_combined.metal
  COMMAND ${CMAKE_COMMAND} -E make_directory ${SEG_METAL_GEN}
  COMMAND ${CMAKE_COMMAND} "-DSEG_METAL_SOURCES=${SEG_METAL_SOURCES_ARG}"
          -DSEG_METAL_OUT=${SEG_METAL_GEN}/seg_combined.metal
          -DSEG_METAL_HEADER=${SEG_METAL_GEN}/seg_metal_source.h
          -P ${CMAKE_SOURCE_DIR}/cmake/EmbedMetal.cmake
  DEPENDS ${SEG_METAL_SOURCES} ${CMAKE_SOURCE_DIR}/cmake/EmbedMetal.cmake
  COMMENT "Embedding Metal source"
  VERBATIM)
add_custom_target(seg_metal_source ALL DEPENDS ${SEG_METAL_GEN}/seg_metal_source.h)

if(APPLE)
  enable_language(OBJCXX)
  add_library(segmetal STATIC src/metal/render_metal.mm ${SEG_METAL_GEN}/seg_metal_source.h)
  add_dependencies(segmetal seg_metal_source)
  target_include_directories(segmetal PUBLIC src/core src/cpu src/metal PRIVATE ${SEG_METAL_GEN})
  target_compile_options(segmetal PRIVATE -fno-objc-arc)
  target_link_libraries(segmetal PUBLIC "-framework Metal" "-framework Foundation")
  target_compile_definitions(AnalogSEG PRIVATE SEG_WITH_METAL=1)
  target_link_libraries(AnalogSEG PRIVATE segmetal)
  add_executable(test_metal tests/test_metal.mm)
  target_include_directories(test_metal PRIVATE tests)
  target_compile_options(test_metal PRIVATE -fno-objc-arc)
  target_link_libraries(test_metal PRIVATE segcore segmetal)
  add_test(NAME metal_vs_cpu COMMAND test_metal)
else()
  # No Metal compiler on Linux: check the generated MSL as C++ through a shim that
  # maps the Metal qualifiers. Catches most porting mistakes before testing on a Mac.
  add_test(NAME metal_source_syntax
    COMMAND ${CMAKE_CXX_COMPILER} -std=c++17 -fsyntax-only -Wno-attributes -Werror=return-type
            -include ${CMAKE_SOURCE_DIR}/tests/metal_shim.h -x c++ ${SEG_METAL_GEN}/seg_combined.metal)
endif()
