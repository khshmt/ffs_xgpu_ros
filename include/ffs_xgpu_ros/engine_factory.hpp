#pragma once
// Picks the inference backend chosen at build time (CMake option FFS_GPU_BACKEND).
#include <memory>
#include <string>

#if defined(FFS_BACKEND_MIGRAPHX)
#include "ffs_xgpu_ros/migraphx_engine.hpp"
#elif defined(FFS_BACKEND_TENSORRT)
#include "ffs_xgpu_ros/trt_engine.hpp"
#elif defined(FFS_BACKEND_LIBTORCH)
#include "ffs_xgpu_ros/torch_engine.hpp"
#else
#error "No GPU backend selected: build with -DFFS_GPU_BACKEND=LIBTORCH, TENSORRT or MIGRAPHX"
#endif

namespace ffs_xgpu {

#if defined(FFS_BACKEND_MIGRAPHX)
using BackendEngine = MigraphxEngine;
constexpr const char* kBackendName = "MIGraphX (AMD ROCm)";
#elif defined(FFS_BACKEND_LIBTORCH)
using BackendEngine = TorchEngine;
constexpr const char* kBackendName = "LibTorch (" FFS_GPU_API_NAME ")";
#else
using BackendEngine = TrtEngine;
constexpr const char* kBackendName = "TensorRT (NVIDIA CUDA)";
#endif

inline std::unique_ptr<InferEngine> makeEngine(const std::string& path) {
  return std::make_unique<BackendEngine>(path);
}

}  // namespace ffs_xgpu
