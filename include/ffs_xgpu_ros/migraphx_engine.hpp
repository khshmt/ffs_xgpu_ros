#pragma once
// MIGraphX backend (AMD ROCm): loads a compiled program (.mxr) produced by ffs_mx_build,
// compiled for the GPU with offload_copy OFF so inputs/outputs live in device buffers we own,
// exactly like the TensorRT path.
//
// MIGraphX drops ONNX output names: compiled outputs are parameters named "main:#output_N".
// If "<engine>.outputs" exists (written by ffs_mx_build, one ONNX output name per line) the
// outputs get those names; otherwise they are called "output_0", "output_1", ...
#include <migraphx/migraphx.hpp>

#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "ffs_xgpu_ros/infer_engine.hpp"

namespace ffs_xgpu {

inline DType fromMigraphx(migraphx_shape_datatype_t t) {
  switch (t) {
    case migraphx_shape_float_type: return DType::kFloat;
    case migraphx_shape_half_type: return DType::kHalf;
    case migraphx_shape_int32_type: return DType::kInt32;
    case migraphx_shape_int64_type: return DType::kInt64;
    case migraphx_shape_int8_type: return DType::kInt8;
    case migraphx_shape_uint8_type: return DType::kUInt8;
    case migraphx_shape_bool_type: return DType::kBool;
    default:
      throw std::runtime_error("unsupported tensor dtype in MIGraphX program I/O");
  }
}

class MigraphxEngine : public InferEngine {
public:
  explicit MigraphxEngine(const std::string& path) {
    if (path.size() >= 5 && path.compare(path.size() - 5, 5, ".onnx") == 0)
      throw std::runtime_error(
        "the MIGraphX backend loads compiled .mxr programs, not ONNX. Run: "
        "rosrun ffs_xgpu_ros ffs_mx_build " + path + " <out.mxr> --fp16");
    if (!std::ifstream(path))
      throw std::runtime_error("cannot open engine file: " + path);
    try {
      migraphx::file_options fo;
      fo.set_file_format("msgpack");
      prog_ = migraphx::load(path.c_str(), fo);
    } catch (const std::exception& e) {
      throw std::runtime_error("MIGraphX load failed (compiled with a different "
                               "MIGraphX version/GPU arch?): " + path + ": " + e.what());
    }

    const std::vector<std::string> out_names = readOutputNames(path + ".outputs");
    const migraphx::shapes out_shapes = prog_.get_output_shapes();
    const size_t n_out = out_shapes.size();

    const migraphx::program_parameter_shapes ps = prog_.get_parameter_shapes();
    std::map<size_t, std::string> out_params;  // output index -> parameter name
    std::vector<std::string> in_params, internal_params;
    for (const char* p : ps.names()) {
      const std::string n = p;
      const auto pos = n.find("#output_");
      if (pos != std::string::npos)
        out_params[std::stoul(n.substr(pos + 8))] = n;
      else if (n.find("scratch") != std::string::npos)
        internal_params.push_back(n);
      else
        in_params.push_back(n);
    }

    // Inputs first (parameter order), then outputs by index (= ONNX output order).
    for (const auto& n : in_params)
      bind(n, ps[n.c_str()], n, true);
    out_tensor_.resize(n_out);
    for (size_t i = 0; i < n_out; ++i) {
      const std::string name =
        i < out_names.size() ? out_names[i] : "output_" + std::to_string(i);
      const auto it = out_params.find(i);
      // Without a parameter MIGraphX returns its own buffer (e.g. the output aliases an
      // input); we still own a buffer and copy into it after each run.
      out_tensor_[i] = it != out_params.end()
                         ? bind(it->second, ps[it->second.c_str()], name, false)
                         : bind("", out_shapes[i], name, false);
    }
    for (const auto& n : internal_params) {  // scratch etc.: allocated here, never exposed
      const migraphx::shape s = ps[n.c_str()];
      void* dev = nullptr;
      FFS_GPU_CHECK(gpuMalloc(&dev, s.bytes()));
      internal_.push_back({n, migraphx::shape(s.type(), s.lengths()), dev});
    }
  }

  ~MigraphxEngine() override {
    for (auto& b : internal_)
      gpuFree(b.dev);
  }

  bool enqueue(gpuStream_t stream) override {
    migraphx::program_parameters pp;
    for (auto& b : bindings_)
      if (!b.param.empty())
        pp.add(b.param.c_str(), migraphx::argument(b.shape, tensors_[b.tensor].dev));
    for (auto& b : internal_)
      pp.add(b.param.c_str(), migraphx::argument(b.shape, b.dev));

    const migraphx::arguments res = prog_.run_async(pp, stream);
    for (size_t i = 0; i < out_tensor_.size() && i < res.size(); ++i) {
      IOTensor& t = tensors_[out_tensor_[i]];
      void* src = res[i].data();
      if (src != t.dev)
        FFS_GPU_CHECK(gpuMemcpyAsync(t.dev, src, t.bytes, gpuMemcpyDeviceToDevice, stream));
    }
    return true;
  }

private:
  struct Binding {
    std::string param;  // MIGraphX parameter name; empty = output without a parameter
    migraphx::shape shape;
    size_t tensor;
  };
  struct Internal {
    std::string param;
    migraphx::shape shape;
    void* dev;
  };

  size_t bind(const std::string& param, const migraphx::shape& s, const std::string& name,
              bool is_input) {
    IOTensor t;
    t.name = name;
    t.is_input = is_input;
    t.type = fromMigraphx(s.type());
    for (size_t d : s.lengths())
      t.dims.push_back(static_cast<int64_t>(d));
    const size_t idx = addTensor(std::move(t));
    if (tensors_[idx].bytes != s.bytes())
      throw std::runtime_error("non-packed MIGraphX shape for '" + name + "'");
    // Own a copy of the shape: handles from parameter_shapes borrow from their parent.
    bindings_.push_back({param, migraphx::shape(s.type(), s.lengths()), idx});
    return idx;
  }

  static std::vector<std::string> readOutputNames(const std::string& file) {
    std::vector<std::string> names;
    std::ifstream f(file);
    for (std::string line; std::getline(f, line);) {
      line.erase(line.find_last_not_of(" \t\r") + 1);
      if (!line.empty())
        names.push_back(line);
    }
    if (names.empty())
      std::cerr << "[MIGraphX] no " << file
                << "; outputs are named output_0, output_1, ..." << std::endl;
    return names;
  }

  migraphx::program prog_;
  std::vector<Binding> bindings_;
  std::vector<Internal> internal_;
  std::vector<size_t> out_tensor_;  // output index -> tensors_ index
};

}  // namespace ffs_xgpu
