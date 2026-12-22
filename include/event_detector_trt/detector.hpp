#pragma once

#include <NvInfer.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace event_detector_trt {

struct TimingInfo {
    double input_copy_ms{0.0};
    double h2d_ms{0.0};
    double enqueue_ms{0.0};
    double inference_ms{0.0};
    double d2h_ms{0.0};
    double output_copy_ms{0.0};
    double total_ms{0.0};
};

struct RawOutput {
    std::vector<float> values;  // contiguous [B, N, 6]
    int batch{0};
    int rows{0};
};

class TensorRTDetector {
public:
    explicit TensorRTDetector(const std::string& engine_path, int gpu_id = 0);
    ~TensorRTDetector();

    TensorRTDetector(const TensorRTDetector&) = delete;
    TensorRTDetector& operator=(const TensorRTDetector&) = delete;

    // Input is the existing Stack_Batch_Img output: contiguous float32 NCHW [B,3,H,W].
    // The ONNX graph's end-to-end NMS is already embedded in the serialized engine.
    // Output is float32 [B,N,6] with rows [x1,y1,x2,y2,confidence,class_id].
    RawOutput infer_batch_raw(const float* nchw,
                              int batch,
                              int channels,
                              int height,
                              int width);

    TimingInfo last_timing() const;

    const std::string& engine_path() const noexcept { return engine_path_; }
    const std::string& input_name() const noexcept { return input_name_; }
    const std::string& output_name() const noexcept { return output_name_; }
    const std::string& input_dtype() const noexcept { return input_dtype_name_; }
    const std::string& output_dtype() const noexcept { return output_dtype_name_; }
    int gpu_id() const noexcept { return gpu_id_; }
    std::string profile_summary() const;

private:
    class Logger final : public nvinfer1::ILogger {
    public:
        void log(Severity severity, const char* message) noexcept override;
    };

    void load_engine();
    void inspect_engine();
    void create_cuda_resources();
    void ensure_capacity(size_t input_bytes, size_t output_bytes);
    void release_cuda_resources() noexcept;
    static size_t data_type_size(nvinfer1::DataType type);
    static std::string data_type_name(nvinfer1::DataType type);
    static std::string dims_to_string(const nvinfer1::Dims& dims);

    std::string engine_path_;
    int gpu_id_{0};
    Logger logger_;

    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;

    std::string input_name_;
    std::string output_name_;
    nvinfer1::DataType input_type_{nvinfer1::DataType::kFLOAT};
    nvinfer1::DataType output_type_{nvinfer1::DataType::kFLOAT};
    std::string input_dtype_name_;
    std::string output_dtype_name_;

    cudaStream_t stream_{nullptr};
    cudaEvent_t h2d_start_{nullptr};
    cudaEvent_t h2d_end_{nullptr};
    cudaEvent_t infer_start_{nullptr};
    cudaEvent_t infer_end_{nullptr};
    cudaEvent_t d2h_start_{nullptr};
    cudaEvent_t d2h_end_{nullptr};

    void* device_input_{nullptr};
    void* device_output_{nullptr};
    void* host_input_{nullptr};
    void* host_output_{nullptr};
    size_t device_input_capacity_{0};
    size_t device_output_capacity_{0};
    size_t host_input_capacity_{0};
    size_t host_output_capacity_{0};

    mutable std::mutex mutex_;
    TimingInfo last_timing_;
};

}  // namespace event_detector_trt
