#pragma once
// Thin vendor-neutral layer over the GPU runtime: CUDA on NVIDIA, HIP on AMD (ROCm).
// The node only needs streams, device/pinned allocation and async copies, which map 1:1.
// HIP is selected by defining FFS_USE_HIP (CMake does this for FFS_GPU_BACKEND=MIGRAPHX).
#include <stdexcept>
#include <string>

#if defined(FFS_USE_HIP)
#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__
#endif
#include <hip/hip_runtime_api.h>

using gpuStream_t = hipStream_t;
using gpuError_t = hipError_t;
#define gpuSuccess hipSuccess
#define gpuGetErrorString hipGetErrorString
#define gpuMalloc hipMalloc
#define gpuFree hipFree
#define gpuMallocHost(ptr, bytes) hipHostMalloc((ptr), (bytes), hipHostMallocDefault)
#define gpuFreeHost hipHostFree
#define gpuMemcpyAsync hipMemcpyAsync
#define gpuMemcpyHostToDevice hipMemcpyHostToDevice
#define gpuMemcpyDeviceToHost hipMemcpyDeviceToHost
#define gpuMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define gpuStreamCreate hipStreamCreate
#define gpuStreamSynchronize hipStreamSynchronize
#define gpuStreamDestroy hipStreamDestroy
#define FFS_GPU_API_NAME "HIP"

#else
#include <cuda_runtime_api.h>

using gpuStream_t = cudaStream_t;
using gpuError_t = cudaError_t;
#define gpuSuccess cudaSuccess
#define gpuGetErrorString cudaGetErrorString
#define gpuMalloc cudaMalloc
#define gpuFree cudaFree
#define gpuMallocHost cudaMallocHost
#define gpuFreeHost cudaFreeHost
#define gpuMemcpyAsync cudaMemcpyAsync
#define gpuMemcpyHostToDevice cudaMemcpyHostToDevice
#define gpuMemcpyDeviceToHost cudaMemcpyDeviceToHost
#define gpuMemcpyDeviceToDevice cudaMemcpyDeviceToDevice
#define gpuStreamCreate cudaStreamCreate
#define gpuStreamSynchronize cudaStreamSynchronize
#define gpuStreamDestroy cudaStreamDestroy
#define FFS_GPU_API_NAME "CUDA"
#endif

#define FFS_GPU_CHECK(call)                                                   \
  do {                                                                        \
    gpuError_t err__ = (call);                                                \
    if (err__ != gpuSuccess)                                                  \
      throw std::runtime_error(std::string(FFS_GPU_API_NAME " error: ") +     \
                               gpuGetErrorString(err__) + " at " + __FILE__ + \
                               ":" + std::to_string(__LINE__));               \
  } while (0)
