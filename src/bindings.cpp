#include "event_detector_trt/detector.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cstring>
#include <string>

namespace py = pybind11;
using event_detector_trt::RawOutput;
using event_detector_trt::TensorRTDetector;

PYBIND11_MODULE(_event_detector_trt, m) {
    m.doc() = "Native TensorRT C++ inference for YOLOv10 end-to-end engines";
    m.attr("__version__") = "0.1.0";

    py::class_<TensorRTDetector>(m, "TensorRTDetector")
        .def(py::init<const std::string&, int>(),
             py::arg("engine_path"), py::arg("gpu_id") = 0)
        .def("infer_batch_raw", [](TensorRTDetector& detector, const py::array& input) {
            if (!input.dtype().is(py::dtype::of<float>())) {
                throw py::type_error("input must be float32 NCHW; do not pass uint8 images or float16 arrays");
            }
            if ((input.flags() & py::array::c_style) == 0) {
                throw py::value_error("input must be C-contiguous; use np.ascontiguousarray(input)");
            }
            const auto info = input.request();
            if (info.ndim != 4 || info.shape[1] != 3) {
                throw py::value_error("input must have shape [B,3,H,W]");
            }
            const int batch = static_cast<int>(info.shape[0]);
            const int channels = static_cast<int>(info.shape[1]);
            const int height = static_cast<int>(info.shape[2]);
            const int width = static_cast<int>(info.shape[3]);
            const auto* data = static_cast<const float*>(info.ptr);

            RawOutput raw;
            {
                py::gil_scoped_release release;
                raw = detector.infer_batch_raw(data, batch, channels, height, width);
            }

            py::array_t<float> output({static_cast<py::ssize_t>(raw.batch),
                                       static_cast<py::ssize_t>(raw.rows),
                                       static_cast<py::ssize_t>(6)});
            std::memcpy(output.mutable_data(), raw.values.data(), raw.values.size() * sizeof(float));
            return output;
        }, py::arg("nchw"),
        R"doc(Run the serialized TensorRT engine. Input: contiguous float32 [B,3,H,W].
Output: float32 [B,N,6] rows [x1,y1,x2,y2,confidence,class_id].
The model's embedded end-to-end NMS is retained; no extra NMS is applied here.)doc")
        .def_property_readonly("engine_path", &TensorRTDetector::engine_path)
        .def_property_readonly("gpu_id", &TensorRTDetector::gpu_id)
        .def_property_readonly("input_name", &TensorRTDetector::input_name)
        .def_property_readonly("output_name", &TensorRTDetector::output_name)
        .def_property_readonly("input_dtype", &TensorRTDetector::input_dtype)
        .def_property_readonly("output_dtype", &TensorRTDetector::output_dtype)
        .def_property_readonly("profile_summary", &TensorRTDetector::profile_summary)
        .def_property_readonly("last_timing", [](const TensorRTDetector& detector) {
            const auto t = detector.last_timing();
            py::dict result;
            result["input_copy_ms"] = t.input_copy_ms;
            result["h2d_ms"] = t.h2d_ms;
            result["enqueue_ms"] = t.enqueue_ms;
            result["inference_ms"] = t.inference_ms;
            result["d2h_ms"] = t.d2h_ms;
            result["output_copy_ms"] = t.output_copy_ms;
            result["total_ms"] = t.total_ms;
            return result;
        });
}
