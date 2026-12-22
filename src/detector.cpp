#include "event_detector_trt/detector.hpp"

#include <NvInferPlugin.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <cstdio>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace event_detector_trt {
namespace {
using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point begin, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

size_t checked_product(size_t a, size_t b, const char* what) {
    if (b != 0 && a > std::numeric_limits<size_t>::max() / b) {
        throw std::overflow_error(std::string("size overflow while calculating ") + what);
    }
    return a * b;
}
}  // namespace

void TensorRTDetector::Logger::log(Severity severity, const char* message) noexcept {
    if (message == nullptr) return;
    if (severity <= Severity::kWARNING) {
        // Keep TensorRT output concise; errors are still visible in the terminal.
        std::fprintf(stderr, "[TensorRT] %s\n", message);
    }
}

TensorRTDetector::TensorRTDetector(const std::string& engine_path, int gpu_id)
    : engine_path_(engine_path), gpu_id_(gpu_id) {
    if (engine_path_.empty()) {
        throw std::invalid_argument("engine_path must not be empty");
    }
    if (gpu_id_ < 0) {
        throw std::invalid_argument("gpu_id must be non-negative");
    }

    check_cuda(cudaSetDevice(gpu_id_), "cudaSetDevice");
    if (!initLibNvInferPlugins(&logger_, "")) {
        throw std::runtime_error("initLibNvInferPlugins failed");
    }
    load_engine();
    inspect_engine();
    create_cuda_resources();
}

TensorRTDetector::~TensorRTDetector() {
    release_cuda_resources();
    // TensorRT objects are destroyed in reverse member order after this body:
    // execution context -> engine -> runtime.
}

void TensorRTDetector::load_engine() {
    std::ifstream file(engine_path_, std::ios::binary | std::ios::ate);
    if (!file) {
        throw std::runtime_error("cannot open TensorRT engine: " + engine_path_);
    }
    const std::streamsize size = file.tellg();
    if (size <= 0) {
        throw std::runtime_error("TensorRT engine file is empty: " + engine_path_);
    }
    file.seekg(0, std::ios::beg);
    std::vector<char> bytes(static_cast<size_t>(size));
    if (!file.read(bytes.data(), size)) {
        throw std::runtime_error("failed to read TensorRT engine: " + engine_path_);
    }

    runtime_.reset(nvinfer1::createInferRuntime(logger_));
    if (!runtime_) {
        throw std::runtime_error("createInferRuntime failed");
    }
    engine_.reset(runtime_->deserializeCudaEngine(bytes.data(), bytes.size()));
    if (!engine_) {
        throw std::runtime_error(
            "deserializeCudaEngine failed. Check TensorRT engine/runtime version and plugin availability.");
    }
    context_.reset(engine_->createExecutionContext());
    if (!context_) {
        throw std::runtime_error("createExecutionContext failed");
    }
}

void TensorRTDetector::inspect_engine() {
    int input_count = 0;
    int output_count = 0;
    for (int i = 0; i < engine_->getNbIOTensors(); ++i) {
        const char* name = engine_->getIOTensorName(i);
        if (name == nullptr) continue;
        const auto mode = engine_->getTensorIOMode(name);
        if (mode == nvinfer1::TensorIOMode::kINPUT) {
            ++input_count;
            input_name_ = name;
        } else if (mode == nvinfer1::TensorIOMode::kOUTPUT) {
            ++output_count;
            output_name_ = name;
        }
    }

    if (input_count != 1 || output_count != 1) {
        std::ostringstream message;
        message << "This detector expects exactly one input and one output tensor, but engine has "
                << input_count << " input(s) and " << output_count << " output(s)";
        throw std::runtime_error(message.str());
    }

    input_type_ = engine_->getTensorDataType(input_name_.c_str());
    output_type_ = engine_->getTensorDataType(output_name_.c_str());
    input_dtype_name_ = data_type_name(input_type_);
    output_dtype_name_ = data_type_name(output_type_);

    if (input_type_ != nvinfer1::DataType::kFLOAT && input_type_ != nvinfer1::DataType::kHALF) {
        throw std::runtime_error("TensorRT input must be float32 or float16; got " + input_dtype_name_);
    }
    if (output_type_ != nvinfer1::DataType::kFLOAT && output_type_ != nvinfer1::DataType::kHALF) {
        throw std::runtime_error("TensorRT output must be float32 or float16; got " + output_dtype_name_);
    }

    const nvinfer1::Dims input_dims = engine_->getTensorShape(input_name_.c_str());
    if (input_dims.nbDims != 4 || (input_dims.d[1] > 0 && input_dims.d[1] != 3)) {
        throw std::runtime_error("Expected TensorRT input shape [B,3,H,W], got " + dims_to_string(input_dims));
    }
}

void TensorRTDetector::create_cuda_resources() {
    check_cuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
    check_cuda(cudaEventCreate(&h2d_start_), "cudaEventCreate(h2d_start)");
    check_cuda(cudaEventCreate(&h2d_end_), "cudaEventCreate(h2d_end)");
    check_cuda(cudaEventCreate(&infer_start_), "cudaEventCreate(infer_start)");
    check_cuda(cudaEventCreate(&infer_end_), "cudaEventCreate(infer_end)");
    check_cuda(cudaEventCreate(&d2h_start_), "cudaEventCreate(d2h_start)");
    check_cuda(cudaEventCreate(&d2h_end_), "cudaEventCreate(d2h_end)");
}

void TensorRTDetector::ensure_capacity(size_t input_bytes, size_t output_bytes) {
    if (input_bytes > device_input_capacity_) {
        if (device_input_ != nullptr) check_cuda(cudaFree(device_input_), "cudaFree(device_input)");
        check_cuda(cudaMalloc(&device_input_, input_bytes), "cudaMalloc(device_input)");
        device_input_capacity_ = input_bytes;
    }
    if (output_bytes > device_output_capacity_) {
        if (device_output_ != nullptr) check_cuda(cudaFree(device_output_), "cudaFree(device_output)");
        check_cuda(cudaMalloc(&device_output_, output_bytes), "cudaMalloc(device_output)");
        device_output_capacity_ = output_bytes;
    }
    if (input_bytes > host_input_capacity_) {
        if (host_input_ != nullptr) check_cuda(cudaFreeHost(host_input_), "cudaFreeHost(host_input)");
        check_cuda(cudaHostAlloc(&host_input_, input_bytes, cudaHostAllocDefault), "cudaHostAlloc(host_input)");
        host_input_capacity_ = input_bytes;
    }
    if (output_bytes > host_output_capacity_) {
        if (host_output_ != nullptr) check_cuda(cudaFreeHost(host_output_), "cudaFreeHost(host_output)");
        check_cuda(cudaHostAlloc(&host_output_, output_bytes, cudaHostAllocDefault), "cudaHostAlloc(host_output)");
        host_output_capacity_ = output_bytes;
    }
}

void TensorRTDetector::release_cuda_resources() noexcept {
    if (stream_ != nullptr) cudaStreamSynchronize(stream_);
    if (h2d_start_ != nullptr) cudaEventDestroy(h2d_start_);
    if (h2d_end_ != nullptr) cudaEventDestroy(h2d_end_);
    if (infer_start_ != nullptr) cudaEventDestroy(infer_start_);
    if (infer_end_ != nullptr) cudaEventDestroy(infer_end_);
    if (d2h_start_ != nullptr) cudaEventDestroy(d2h_start_);
    if (d2h_end_ != nullptr) cudaEventDestroy(d2h_end_);
    if (device_input_ != nullptr) cudaFree(device_input_);
    if (device_output_ != nullptr) cudaFree(device_output_);
    if (host_input_ != nullptr) cudaFreeHost(host_input_);
    if (host_output_ != nullptr) cudaFreeHost(host_output_);
    if (stream_ != nullptr) cudaStreamDestroy(stream_);
    stream_ = nullptr;
    h2d_start_ = h2d_end_ = infer_start_ = infer_end_ = d2h_start_ = d2h_end_ = nullptr;
    device_input_ = device_output_ = host_input_ = host_output_ = nullptr;
    device_input_capacity_ = device_output_capacity_ = 0;
    host_input_capacity_ = host_output_capacity_ = 0;
}

size_t TensorRTDetector::data_type_size(nvinfer1::DataType type) {
    switch (type) {
        case nvinfer1::DataType::kFLOAT: return sizeof(float);
        case nvinfer1::DataType::kHALF: return sizeof(__half);
        default: throw std::runtime_error("unsupported TensorRT tensor data type");
    }
}

std::string TensorRTDetector::data_type_name(nvinfer1::DataType type) {
    switch (type) {
        case nvinfer1::DataType::kFLOAT: return "float32";
        case nvinfer1::DataType::kHALF: return "float16";
        case nvinfer1::DataType::kINT8: return "int8";
        case nvinfer1::DataType::kINT32: return "int32";
        case nvinfer1::DataType::kBOOL: return "bool";
        default: return "unknown";
    }
}

std::string TensorRTDetector::dims_to_string(const nvinfer1::Dims& dims) {
    std::ostringstream out;
    out << '[';
    for (int i = 0; i < dims.nbDims; ++i) {
        if (i) out << ',';
        out << dims.d[i];
    }
    out << ']';
    return out.str();
}

RawOutput TensorRTDetector::infer_batch_raw(const float* nchw,
                                            int batch,
                                            int channels,
                                            int height,
                                            int width) {
    std::lock_guard<std::mutex> guard(mutex_);
    if (nchw == nullptr) throw std::invalid_argument("input pointer is null");
    if (batch <= 0 || channels != 3 || height <= 0 || width <= 0) {
        throw std::invalid_argument("input must have shape [B,3,H,W] with positive dimensions");
    }

    check_cuda(cudaSetDevice(gpu_id_), "cudaSetDevice");
    const auto total_start = Clock::now();

    nvinfer1::Dims input_dims{};
    input_dims.nbDims = 4;
    input_dims.d[0] = batch;
    input_dims.d[1] = channels;
    input_dims.d[2] = height;
    input_dims.d[3] = width;
    if (!context_->setInputShape(input_name_.c_str(), input_dims)) {
        throw std::runtime_error(
            "TensorRT rejected input shape " + dims_to_string(input_dims) +
            ". Check the engine optimization profile (min/opt/max shapes).");
    }

    const nvinfer1::Dims output_dims = context_->getTensorShape(output_name_.c_str());
    if (output_dims.nbDims != 3 || output_dims.d[0] != batch ||
        output_dims.d[1] <= 0 || output_dims.d[2] != 6) {
        throw std::runtime_error("Expected output [B,N,6], got " + dims_to_string(output_dims));
    }
    const int rows = output_dims.d[1];
    const size_t input_elements = checked_product(
        checked_product(static_cast<size_t>(batch), static_cast<size_t>(channels), "input elements"),
        checked_product(static_cast<size_t>(height), static_cast<size_t>(width), "input plane"),
        "input elements");
    const size_t output_elements = checked_product(
        checked_product(static_cast<size_t>(batch), static_cast<size_t>(rows), "output elements"),
        static_cast<size_t>(6), "output elements");
    const size_t input_bytes = checked_product(input_elements, data_type_size(input_type_), "input bytes");
    const size_t output_bytes = checked_product(output_elements, data_type_size(output_type_), "output bytes");
    ensure_capacity(input_bytes, output_bytes);

    const auto input_copy_start = Clock::now();
    if (input_type_ == nvinfer1::DataType::kFLOAT) {
        std::memcpy(host_input_, nchw, input_elements * sizeof(float));
    } else {
        auto* half_ptr = static_cast<__half*>(host_input_);
        for (size_t i = 0; i < input_elements; ++i) half_ptr[i] = __float2half(nchw[i]);
    }
    const auto input_copy_end = Clock::now();

    if (!context_->setTensorAddress(input_name_.c_str(), device_input_)) {
        throw std::runtime_error("setTensorAddress failed for input tensor " + input_name_);
    }
    if (!context_->setTensorAddress(output_name_.c_str(), device_output_)) {
        throw std::runtime_error("setTensorAddress failed for output tensor " + output_name_);
    }

    check_cuda(cudaEventRecord(h2d_start_, stream_), "cudaEventRecord(h2d_start)");
    check_cuda(cudaMemcpyAsync(device_input_, host_input_, input_bytes,
                               cudaMemcpyHostToDevice, stream_), "cudaMemcpyAsync(H2D)");
    check_cuda(cudaEventRecord(h2d_end_, stream_), "cudaEventRecord(h2d_end)");

    check_cuda(cudaEventRecord(infer_start_, stream_), "cudaEventRecord(infer_start)");
    const auto enqueue_start = Clock::now();
    if (!context_->enqueueV3(stream_)) {
        throw std::runtime_error("TensorRT enqueueV3 failed");
    }
    const auto enqueue_end = Clock::now();
    check_cuda(cudaEventRecord(infer_end_, stream_), "cudaEventRecord(infer_end)");

    check_cuda(cudaEventRecord(d2h_start_, stream_), "cudaEventRecord(d2h_start)");
    check_cuda(cudaMemcpyAsync(host_output_, device_output_, output_bytes,
                               cudaMemcpyDeviceToHost, stream_), "cudaMemcpyAsync(D2H)");
    check_cuda(cudaEventRecord(d2h_end_, stream_), "cudaEventRecord(d2h_end)");
    check_cuda(cudaStreamSynchronize(stream_), "cudaStreamSynchronize");

    float h2d_ms = 0.0f, inference_ms = 0.0f, d2h_ms = 0.0f;
    check_cuda(cudaEventElapsedTime(&h2d_ms, h2d_start_, h2d_end_), "cudaEventElapsedTime(H2D)");
    check_cuda(cudaEventElapsedTime(&inference_ms, infer_start_, infer_end_), "cudaEventElapsedTime(inference)");
    check_cuda(cudaEventElapsedTime(&d2h_ms, d2h_start_, d2h_end_), "cudaEventElapsedTime(D2H)");

    RawOutput result;
    result.batch = batch;
    result.rows = rows;
    result.values.resize(output_elements);

    const auto output_copy_start = Clock::now();
    if (output_type_ == nvinfer1::DataType::kFLOAT) {
        std::memcpy(result.values.data(), host_output_, output_elements * sizeof(float));
    } else {
        const auto* half_ptr = static_cast<const __half*>(host_output_);
        for (size_t i = 0; i < output_elements; ++i) result.values[i] = __half2float(half_ptr[i]);
    }
    const auto output_copy_end = Clock::now();
    const auto total_end = Clock::now();

    last_timing_.input_copy_ms = elapsed_ms(input_copy_start, input_copy_end);
    last_timing_.h2d_ms = h2d_ms;
    last_timing_.enqueue_ms = elapsed_ms(enqueue_start, enqueue_end);
    last_timing_.inference_ms = inference_ms;
    last_timing_.d2h_ms = d2h_ms;
    last_timing_.output_copy_ms = elapsed_ms(output_copy_start, output_copy_end);
    last_timing_.total_ms = elapsed_ms(total_start, total_end);
    return result;
}

TimingInfo TensorRTDetector::last_timing() const {
    std::lock_guard<std::mutex> guard(mutex_);
    return last_timing_;
}

std::string TensorRTDetector::profile_summary() const {
    std::lock_guard<std::mutex> guard(mutex_);
    std::ostringstream out;
    const int profiles = engine_->getNbOptimizationProfiles();
    out << "profiles=" << profiles;
    for (int p = 0; p < profiles; ++p) {
        const auto min_dims = engine_->getProfileShape(input_name_.c_str(), p, nvinfer1::OptProfileSelector::kMIN);
        const auto opt_dims = engine_->getProfileShape(input_name_.c_str(), p, nvinfer1::OptProfileSelector::kOPT);
        const auto max_dims = engine_->getProfileShape(input_name_.c_str(), p, nvinfer1::OptProfileSelector::kMAX);
        out << "; profile" << p
            << " min=" << dims_to_string(min_dims)
            << " opt=" << dims_to_string(opt_dims)
            << " max=" << dims_to_string(max_dims);
    }
    return out.str();
}

}  // namespace event_detector_trt
