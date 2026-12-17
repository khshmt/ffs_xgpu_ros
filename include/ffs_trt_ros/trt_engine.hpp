#pragma once
// Minimal TensorRT 10 engine wrapper: static shapes, one device buffer per I/O tensor,
// buffers can be aliased so engine N's output feeds engine N+1's input with no copy.
#include <NvInfer.h>
#include <cuda_runtime_api.h>

#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#define FFS_CUDA_CHECK(call)                                                   \
  do {                                                                         \
    cudaError_t err__ = (call);                                                \
    if (err__ != cudaSuccess)                                                  \
      throw std::runtime_error(std::string("CUDA error: ") +                   \
                               cudaGetErrorString(err__) + " at " + __FILE__ + \
                               ":" + std::to_string(__LINE__));                \
  } while (0)

namespace ffs_trt {

class TrtLogger : public nvinfer1::ILogger {
public:
  void log(Severity s, const char* msg) noexcept override {
    if (s <= Severity::kWARNING)
      std::cerr << "[TRT] " << msg << std::endl;
  }
};

struct IOTensor {
  std::string name;
  nvinfer1::Dims dims{};
  nvinfer1::DataType type{};
  bool is_input{false};
  size_t count{0};
  size_t bytes{0};
  void* dev{nullptr}; // device memory pointer for this tensor
  bool owned{true}; // whether this tensor owns the device memory
};

inline size_t elemSize(nvinfer1::DataType t) {
  switch (t) {
    case nvinfer1::DataType::kFLOAT:
      return 4;
    case nvinfer1::DataType::kHALF:
      return 2;
    case nvinfer1::DataType::kINT32:
      return 4;
    case nvinfer1::DataType::kINT8:
      return 1;
    case nvinfer1::DataType::kBOOL:
      return 1;
    default:
      throw std::runtime_error("unsupported tensor dtype in engine I/O");
  }
}

class TrtEngine {
public:
  explicit TrtEngine(const std::string& path) {
    // std::ios::binary: open the file in binary mode
    // std::ios::ate: open at the end to get file size easily
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f)
      throw std::runtime_error("cannot open engine file: " + path);
    const size_t n = static_cast<size_t>(f.tellg()); // f.tellg() gives the file size in bytes since we opened with ios::ate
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
      t.dims = engine_->getTensorShape(t.name.c_str());
      t.type = engine_->getTensorDataType(t.name.c_str());
      t.is_input = engine_->getTensorIOMode(t.name.c_str()) ==
                   nvinfer1::TensorIOMode::kINPUT;
      t.count = 1;
      for (int d = 0; d < t.dims.nbDims; ++d) {
        if (t.dims.d[d] < 0)
          throw std::runtime_error("dynamic shape on '" + t.name +
                                   "': export/build with static shapes");
        t.count *= static_cast<size_t>(t.dims.d[d]);
      }
      t.bytes = t.count * elemSize(t.type);
      FFS_CUDA_CHECK(cudaMalloc(&t.dev, t.bytes));
      tensors_.push_back(t);
    }
  }

  ~TrtEngine() {
    for (auto& t : tensors_)
      if (t.owned && t.dev)
        cudaFree(t.dev);
  }
  TrtEngine(const TrtEngine&) = delete;
  TrtEngine& operator=(const TrtEngine&) = delete;

  std::vector<IOTensor>& tensors() { return tensors_; }

  IOTensor* find(const std::string& name) {
    for (auto& t : tensors_)
      if (t.name == name)
        return &t;
    return nullptr;
  }

  // Point an input at memory owned by someone else (e.g. a previous engine's output).
  void alias(const std::string& name, void* ptr) {
    IOTensor* t = find(name);
    if (!t)
      throw std::runtime_error("alias: no tensor " + name);
    if (t->owned && t->dev)
      cudaFree(t->dev);
    t->dev = ptr;
    t->owned = false;
  }

  bool enqueue(cudaStream_t stream) {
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
  std::vector<IOTensor> tensors_;
};

}  // namespace ffs_trt
