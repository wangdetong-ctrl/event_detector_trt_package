cmake_minimum_required(VERSION 3.20)
project(event_detector_trt LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT TENSORRT_ROOT AND DEFINED ENV{TENSORRT_ROOT})
    set(TENSORRT_ROOT "$ENV{TENSORRT_ROOT}" CACHE PATH "TensorRT SDK root")
endif()
if(NOT TENSORRT_ROOT)
    message(FATAL_ERROR "Set TENSORRT_ROOT to the extracted TensorRT SDK directory")
endif()

if(NOT CUDAToolkit_ROOT AND DEFINED ENV{CUDAToolkit_ROOT})
    set(CUDAToolkit_ROOT "$ENV{CUDAToolkit_ROOT}" CACHE PATH "CUDA Toolkit root")
endif()
find_package(CUDAToolkit REQUIRED)
find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)

execute_process(
    COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
    OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET)
if(PYBIND11_CMAKE_DIR)
    list(APPEND CMAKE_PREFIX_PATH "${PYBIND11_CMAKE_DIR}")
endif()
find_package(pybind11 CONFIG REQUIRED)

find_path(TENSORRT_INCLUDE_DIR
    NAMES NvInfer.h
    HINTS "${TENSORRT_ROOT}/include"
    REQUIRED)
find_library(TENSORRT_NVINFER_LIBRARY
    NAMES nvinfer
    HINTS "${TENSORRT_ROOT}/lib" "${TENSORRT_ROOT}/lib64"
    REQUIRED)
find_library(TENSORRT_PLUGIN_LIBRARY
    NAMES nvinfer_plugin
    HINTS "${TENSORRT_ROOT}/lib" "${TENSORRT_ROOT}/lib64"
    REQUIRED)

pybind11_add_module(_event_detector_trt MODULE
    src/bindings.cpp
    src/detector.cpp)

target_include_directories(_event_detector_trt PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${TENSORRT_INCLUDE_DIR}")
target_link_libraries(_event_detector_trt PRIVATE
    "${TENSORRT_NVINFER_LIBRARY}"
    "${TENSORRT_PLUGIN_LIBRARY}"
    CUDA::cudart)
target_compile_options(_event_detector_trt PRIVATE -O3 -Wall -Wextra -Wpedantic)

set(TRT_RUNTIME_DIR "${TENSORRT_ROOT}/lib")
set(CUDA_RUNTIME_DIR "${CUDAToolkit_ROOT}/lib64")
set_target_properties(_event_detector_trt PROPERTIES
    BUILD_RPATH "${TRT_RUNTIME_DIR};${CUDA_RUNTIME_DIR}"
    INSTALL_RPATH "${TRT_RUNTIME_DIR};${CUDA_RUNTIME_DIR}"
    INSTALL_RPATH_USE_LINK_PATH TRUE)

install(TARGETS _event_detector_trt LIBRARY DESTINATION event_detector_trt)
