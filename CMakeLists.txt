cmake_minimum_required(VERSION 3.10)
project(ffs_xgpu_ros LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---- GPU backend: chosen at build time -------------------------------------------------
#   -DFFS_GPU_BACKEND=LIBTORCH   NVIDIA (CUDA torch) or AMD (ROCm torch), TorchScript model  (default)
#   -DFFS_GPU_BACKEND=TENSORRT   NVIDIA: CUDA + TensorRT engine
#   -DFFS_GPU_BACKEND=MIGRAPHX   AMD:    ROCm/HIP + MIGraphX (needs MIGraphX matching the ROCm runtime)
# The value is cached: when switching, clean the build first (catkin clean -y, or rm -rf build devel).
set(FFS_GPU_BACKEND "LIBTORCH" CACHE STRING "Inference backend: LIBTORCH, TENSORRT or MIGRAPHX")
set_property(CACHE FFS_GPU_BACKEND PROPERTY STRINGS LIBTORCH TENSORRT MIGRAPHX)
string(TOUPPER "${FFS_GPU_BACKEND}" FFS_GPU_BACKEND_UC)

find_package(catkin REQUIRED COMPONENTS roscpp sensor_msgs geometry_msgs message_filters cv_bridge)
find_package(OpenCV REQUIRED)

set(FFS_BACKEND_INCLUDES "")
set(FFS_BACKEND_LIBS "")
set(FFS_BACKEND_DEFS "")
set(FFS_BACKEND_CXX_FLAGS "")

if(FFS_GPU_BACKEND_UC STREQUAL "LIBTORCH")
  # Torch_DIR / CMAKE_PREFIX_PATH must point at the installed torch:
  #   python -c "import torch; print(torch.utils.cmake_prefix_path)"
  # On ROCm torch, TorchConfig also needs the HIP CMake configs (rocm[devel]) on CMAKE_PREFIX_PATH.
  # ROCm torch's Caffe2 targets link hip::amdhip64 but only find HIP under ROCM_PATH (default
  # /opt/rocm). Find HIP ourselves first so the target exists; harmless no-op for CUDA torch.
  if(DEFINED ENV{ROCM_PATH} AND NOT DEFINED ROCM_PATH)
    set(ROCM_PATH "$ENV{ROCM_PATH}")
  endif()
  if(ROCM_PATH)
    list(APPEND CMAKE_PREFIX_PATH "${ROCM_PATH}" "${ROCM_PATH}/lib/cmake")
  endif()
  find_package(hip QUIET)
  find_package(Torch REQUIRED)

  set(FFS_BACKEND_LIBS ${TORCH_LIBRARIES})
  set(FFS_BACKEND_DEFS FFS_BACKEND_LIBTORCH)
  if(TARGET torch_hip)   # ROCm torch: gpu_runtime.hpp must use HIP, not CUDA
    list(APPEND FFS_BACKEND_DEFS FFS_USE_HIP)
    # The pip torch wheel's RUNPATH points at AMD's build machine, so libtorch's ROCm dependencies
    # are not found at link or run time. Link them directly: our own RPATH then finds them.
    set(FFS_ROCM_EXTRA_LIBS "")
    foreach(lib MIOpen hiprtc hipblas hipfft hiprand hipsparse hipsolver rocsolver hipsparselt
                rocblas hipblaslt rccl roctracer64
                host-math/lib/librocm-openblas rocm_sysdeps/lib/liblzma)
      if(NOT lib MATCHES "/")
        set(lib "lib${lib}")
      endif()
      if(EXISTS "${ROCM_PATH}/lib/${lib}.so")
        list(APPEND FFS_ROCM_EXTRA_LIBS "${ROCM_PATH}/lib/${lib}.so")
      else()
        message(WARNING "ROCm library not found: ${ROCM_PATH}/lib/${lib}.so")
      endif()
    endforeach()
    if(FFS_ROCM_EXTRA_LIBS)
      list(APPEND FFS_BACKEND_LIBS -Wl,--no-as-needed ${FFS_ROCM_EXTRA_LIBS} -Wl,--as-needed)
    endif()
  endif()
  # TORCH_CXX_FLAGS carries e.g. -D_GLIBCXX_USE_CXX11_ABI=...; must match the torch build
  separate_arguments(FFS_BACKEND_CXX_FLAGS UNIX_COMMAND "${TORCH_CXX_FLAGS}")

elseif(FFS_GPU_BACKEND_UC STREQUAL "TENSORRT")
  find_package(CUDA REQUIRED)   # legacy module: works with CMake 3.16 on Ubuntu 20.04

  set(TENSORRT_ROOT "/home/hshmt/cpp_ws/libs/TensorRT-10.9.0.34.Linux.x86_64-gnu.cuda-12.8/TensorRT-10.9.0.34" CACHE PATH "TensorRT install root (optional)")
  find_path(TENSORRT_INCLUDE_DIR NvInfer.h
    HINTS ${TENSORRT_ROOT}/include /usr/include/x86_64-linux-gnu /usr/include/aarch64-linux-gnu)
  find_library(TENSORRT_LIB nvinfer
    HINTS ${TENSORRT_ROOT}/lib /usr/lib/x86_64-linux-gnu /usr/lib/aarch64-linux-gnu)
  if(NOT TENSORRT_INCLUDE_DIR OR NOT TENSORRT_LIB)
    message(FATAL_ERROR "TensorRT not found; pass -DTENSORRT_ROOT=/path/to/TensorRT")
  endif()

  set(FFS_BACKEND_INCLUDES ${CUDA_INCLUDE_DIRS} ${TENSORRT_INCLUDE_DIR})
  set(FFS_BACKEND_LIBS ${TENSORRT_LIB} ${CUDA_LIBRARIES})
  set(FFS_BACKEND_DEFS FFS_BACKEND_TENSORRT)

elseif(FFS_GPU_BACKEND_UC STREQUAL "MIGRAPHX")
  # System ROCm (/opt/rocm) is only used if it exists; a pip/pixi ROCm is found via CMAKE_PREFIX_PATH.
  # MIGraphX must be built for the SAME ROCm version as the HIP runtime loaded in the process.
  set(ROCM_PATH "/opt/rocm" CACHE PATH "ROCm install root (only used if it exists)")
  if(EXISTS "${ROCM_PATH}")
    list(APPEND CMAKE_PREFIX_PATH ${ROCM_PATH})
  endif()
  find_package(hip REQUIRED)        # hip::host  -> HIP runtime API (host side only)
  find_package(migraphx REQUIRED)   # migraphx::c -> MIGraphX C/C++ API

  set(FFS_BACKEND_LIBS migraphx::c hip::host)
  set(FFS_BACKEND_DEFS FFS_BACKEND_MIGRAPHX FFS_USE_HIP)

else()
  message(FATAL_ERROR "FFS_GPU_BACKEND must be LIBTORCH, TENSORRT or MIGRAPHX (got '${FFS_GPU_BACKEND}')")
endif()
message(STATUS "ffs_xgpu_ros: GPU backend = ${FFS_GPU_BACKEND_UC}")

catkin_package()

include_directories(include ${catkin_INCLUDE_DIRS} ${OpenCV_INCLUDE_DIRS} ${FFS_BACKEND_INCLUDES})

add_executable(ffs_node src/ffs_node.cpp)
target_compile_definitions(ffs_node PRIVATE ${FFS_BACKEND_DEFS})
target_compile_options(ffs_node PRIVATE ${FFS_BACKEND_CXX_FLAGS})
target_link_libraries(ffs_node ${catkin_LIBRARIES} ${OpenCV_LIBS} ${FFS_BACKEND_LIBS})
install(TARGETS ffs_node RUNTIME DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})

if(FFS_GPU_BACKEND_UC STREQUAL "MIGRAPHX")
  # ONNX -> .mxr compiler (the MIGraphX counterpart of trtexec --saveEngine)
  add_executable(ffs_mx_build src/ffs_mx_build.cpp)
  target_compile_definitions(ffs_mx_build PRIVATE ${FFS_BACKEND_DEFS})
  target_link_libraries(ffs_mx_build ${FFS_BACKEND_LIBS})
  install(TARGETS ffs_mx_build RUNTIME DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})
endif()

catkin_install_python(PROGRAMS scripts/export_model.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})
install(FILES scripts/requirements-export.txt DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})
install(DIRECTORY launch config DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION})
