#pragma once
// TensorRT 10 backend (NVIDIA): loads a serialized .engine built by trtexec.
#include <NvInfer.h>

#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "ffs_xgpu_ros/infer_engine.hpp"

namespace ffs_xgpu {

class TrtLogger : public nvinfer1::ILogger {
public:
  void log(Severity s, const char* msg) noexcept override {
    if (s <= Severity::kWARNING)
      std::cerr << "[TRT] " << msg << std::endl;
  }
};

inline DType fromTrt(nvinfer1::DataType t) {
  switch (t) {
    case nvinfer1::DataType::kFLOAT: return DType::kFloat;
    case nvinfer1::DataType::kHALF: return DType::kHalf;
    case nvinfer1::DataType::kINT32: return DType::kInt32;
    case nvinfer1::DataType::kINT64: return DType::kInt64;
    case nvinfer1::DataType::kINT8: return DType::kInt8;
    case nvinfer1::DataType::kUINT8: return DType::kUInt8;
    case nvinfer1::DataType::kBOOL: return DType::kBool;
    default:
      throw std::runtime_error("unsupported tensor dtype in engine I/O");
  }
}

class TrtEngine : public InferEngine {
public:
  explicit TrtEngine(const std::string& path) {
    // std::ios::binary: open the file in binary mode
    // std::ios::ate: open at the end to get file size easily
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f)
      throw std::runtime_error("cannot open engine file: " + path);
    const size_t n = static_cast<size_t>(f.tellg()); // file size in bytes since we opened with ios::ate
    f.seekg(0); // rewind to the beginning of the file
    std::vector<char> blob(n);
    f.read(blob.data(), static_cast<std::streamsize>(n));

    runtime_.reset(nvinfer1::createInferRuntime(logger_));
    engine_.reset(runtime_->deserializeCudaEngine(blob.data(), n));
    if (!engine_)
      throw std::runtime_error(
        "deserialize failed (engine built with a different TRT/GPU?): " + path);
    ctx_.reset(engine_->createExecutionContext());
    if (!ctx_)
      throw std::runtime_error("createExecutionContext failed");

    for (int i = 0; i < engine_->getNbIOTensors(); ++i) {
      IOTensor t;
      t.name = engine_->getIOTensorName(i);
      const nvinfer1::Dims d = engine_->getTensorShape(t.name.c_str());
      t.dims.assign(d.d, d.d + d.nbDims);
      t.type = fromTrt(engine_->getTensorDataType(t.name.c_str()));
      t.is_input = engine_->getTensorIOMode(t.name.c_str()) ==
                   nvinfer1::TensorIOMode::kINPUT;
      addTensor(std::move(t));
    }
  }

  bool enqueue(gpuStream_t stream) override {
    for (auto& t : tensors_)
      if (!ctx_->setTensorAddress(t.name.c_str(), t.dev))
        return false;
    return ctx_->enqueueV3(stream);
  }

private:
  TrtLogger logger_;  // must outlive runtime_/engine_/ctx_
  std::unique_ptr<nvinfer1::IRuntime> runtime_;
  std::unique_ptr<nvinfer1::ICudaEngine> engine_;
  std::unique_ptr<nvinfer1::IExecutionContext> ctx_;
};

}  // namespace ffs_xgpu
