cmake_minimum_required(VERSION 3.18)
project(AnalogSEG LANGUAGES CXX)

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
