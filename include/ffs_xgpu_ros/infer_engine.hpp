#pragma once
// Backend-neutral inference engine interface: static shapes, one device buffer per I/O tensor,
// buffers can be aliased so engine N's output feeds engine N+1's input with no copy.
// Implementations: TrtEngine (NVIDIA TensorRT), MigraphxEngine (AMD MIGraphX).
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "ffs_xgpu_ros/gpu_runtime.hpp"

namespace ffs_xgpu {

enum class DType { kFloat, kHalf, kInt32, kInt64, kInt8, kUInt8, kBool };

inline size_t elemSize(DType t) {
  switch (t) {
    case DType::kFloat:
    case DType::kInt32:
      return 4;
    case DType::kHalf:
      return 2;
    case DType::kInt64:
      return 8;
    case DType::kInt8:
    case DType::kUInt8:
    case DType::kBool:
      return 1;
  }
  throw std::runtime_error("unsupported tensor dtype in engine I/O");
}

inline const char* dtypeName(DType t) {
  switch (t) {
    case DType::kFloat: return "fp32";
    case DType::kHalf: return "fp16";
    case DType::kInt32: return "int32";
    case DType::kInt64: return "int64";
    case DType::kInt8: return "int8";
    case DType::kUInt8: return "uint8";
    case DType::kBool: return "bool";
  }
  return "?";
}

struct IOTensor {
  std::string name;
  std::vector<int64_t> dims;
  DType type{DType::kFloat};
  bool is_input{false};
  size_t count{0};
  size_t bytes{0};
  void* dev{nullptr};  // device memory pointer for this tensor
  bool owned{true};    // whether this tensor owns the device memory
};

class InferEngine {
public:
  InferEngine() = default;
  virtual ~InferEngine() {
    for (auto& t : tensors_)
      if (t.owned && t.dev)
        gpuFree(t.dev);
  }
  InferEngine(const InferEngine&) = delete;
  InferEngine& operator=(const InferEngine&) = delete;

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
      gpuFree(t->dev);
    t->dev = ptr;
    t->owned = false;
  }

  // Enqueue one inference on `stream`; does not synchronize.
  virtual bool enqueue(gpuStream_t stream) = 0;

protected:
  // Compute count/bytes from dims/type, allocate device memory, append. Returns the index.
  size_t addTensor(IOTensor t) {
    t.count = 1;
    for (int64_t d : t.dims) {
      if (d < 0)
        throw std::runtime_error("dynamic shape on '" + t.name +
                                 "': export/build with static shapes");
      t.count *= static_cast<size_t>(d);
    }
    t.bytes = t.count * elemSize(t.type);
    FFS_GPU_CHECK(gpuMalloc(&t.dev, t.bytes));
    t.owned = true;
    tensors_.push_back(std::move(t));
    return tensors_.size() - 1;
  }

  std::vector<IOTensor> tensors_;
};

}  // namespace ffs_xgpu
