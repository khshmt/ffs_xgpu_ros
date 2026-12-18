#pragma once
// LibTorch backend: runs a TorchScript model on CUDA torch (NVIDIA) or ROCm torch (AMD).
// ROCm torch also calls its device "cuda", so this file is identical for both vendors.
//
// TorchScript files do not record input sizes, so the exporter must store them:
//   torch.jit.save(ts, "model.pt", _extra_files={"ffs_shape": "448 640"})   # "H W"
// Expected signature: forward(left, right) -> disparity, with left/right 1x3xHxW float32
// and H*W output values (a tuple/list is accepted; its first element is used).
#include <torch/cuda.h>
#include <torch/script.h>

#include <sstream>
#include <stdexcept>
#include <string>

#include "ffs_xgpu_ros/infer_engine.hpp"

namespace ffs_xgpu {

class TorchEngine : public InferEngine {
public:
  explicit TorchEngine(const std::string& path) {
    if (!torch::cuda::is_available())
      throw std::runtime_error("LibTorch sees no GPU (driver, permissions or CPU-only torch?)");
    torch::jit::ExtraFilesMap extra{{"ffs_shape", ""}};
    try {
      module_ = torch::jit::load(path, device_, extra);
    } catch (const c10::Error& e) {
      throw std::runtime_error("cannot load TorchScript model " + path + ": " +
                               e.what_without_backtrace());
    }
    module_.eval();

    int64_t h = 0, w = 0;
    std::istringstream ss(extra["ffs_shape"]);
    if (!(ss >> h >> w) || h <= 0 || w <= 0)
      throw std::runtime_error(path + " has no valid 'ffs_shape' extra file (\"H W\"); "
                               "re-export with _extra_files={\"ffs_shape\": \"H W\"}");
    add("left_image", {1, 3, h, w}, true);
    add("right_image", {1, 3, h, w}, true);
    add("disparity", {1, 1, h, w}, false);
  }

  // Torch runs on its own stream, so synchronize around it instead of sharing `stream`.
  bool enqueue(gpuStream_t stream) override {
    c10::InferenceMode guard;
    FFS_GPU_CHECK(gpuStreamSynchronize(stream));  // input copies have landed
    c10::IValue out = module_.forward({view(tensors_[0]), view(tensors_[1])});
    if (out.isTuple())
      out = out.toTuple()->elements().at(0);
    else if (out.isTensorList())
      out = out.toTensorList().get(0);
    const torch::Tensor disp = out.toTensor();
    IOTensor& dst = tensors_[2];
    if (static_cast<size_t>(disp.numel()) != dst.count)
      throw std::runtime_error("model output element count != H*W");
    view(dst).copy_(disp.reshape(dst.dims));
    torch::cuda::synchronize();  // output is ready for the node's copy back
    return true;
  }

private:
  void add(const std::string& name, std::vector<int64_t> dims, bool is_input) {
    IOTensor t;
    t.name = name;
    t.dims = std::move(dims);
    t.is_input = is_input;
    addTensor(std::move(t));
  }

  torch::Tensor view(const IOTensor& t) const {
    return torch::from_blob(t.dev, t.dims,
                            torch::TensorOptions().dtype(torch::kFloat32).device(device_));
  }

  torch::Device device_{torch::kCUDA, 0};
  torch::jit::script::Module module_;
};

}  // namespace ffs_xgpu
