cmake_minimum_required(VERSION 3.10)
project(ffs_xgpu_ros LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---- GPU backend: chosen at build time -------------------------------------------------
#   catkin_make -DFFS_GPU_BACKEND=TENSORRT   NVIDIA: CUDA + TensorRT   (default)
#   catkin_make -DFFS_GPU_BACKEND=MIGRAPHX   AMD:    ROCm/HIP + MIGraphX
# The value is cached: when switching, delete build/ and devel/ first.
set(FFS_GPU_BACKEND "TENSORRT" CACHE STRING "Inference backend: TENSORRT (NVIDIA) or MIGRAPHX (AMD)")
set_property(CACHE FFS_GPU_BACKEND PROPERTY STRINGS TENSORRT MIGRAPHX)
string(TOUPPER "${FFS_GPU_BACKEND}" FFS_GPU_BACKEND_UC)

find_package(catkin REQUIRED COMPONENTS roscpp sensor_msgs geometry_msgs message_filters cv_bridge)
find_package(OpenCV REQUIRED)

if(FFS_GPU_BACKEND_UC STREQUAL "TENSORRT")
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
  set(ROCM_PATH "/opt/rocm" CACHE PATH "ROCm install root")
  list(APPEND CMAKE_PREFIX_PATH ${ROCM_PATH})
  find_package(hip REQUIRED)        # hip::host  -> HIP runtime API (host side only)
  find_package(migraphx REQUIRED)   # migraphx::c -> MIGraphX C/C++ API

  set(FFS_BACKEND_INCLUDES "")
  set(FFS_BACKEND_LIBS migraphx::c hip::host)
  set(FFS_BACKEND_DEFS FFS_BACKEND_MIGRAPHX FFS_USE_HIP)

else()
  message(FATAL_ERROR "FFS_GPU_BACKEND must be TENSORRT or MIGRAPHX (got '${FFS_GPU_BACKEND}')")
endif()
message(STATUS "ffs_xgpu_ros: GPU backend = ${FFS_GPU_BACKEND_UC}")

catkin_package()

include_directories(include ${catkin_INCLUDE_DIRS} ${OpenCV_INCLUDE_DIRS} ${FFS_BACKEND_INCLUDES})

add_executable(ffs_node src/ffs_node.cpp)
target_compile_definitions(ffs_node PRIVATE ${FFS_BACKEND_DEFS})
target_link_libraries(ffs_node ${catkin_LIBRARIES} ${OpenCV_LIBS} ${FFS_BACKEND_LIBS})
install(TARGETS ffs_node RUNTIME DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})

if(FFS_GPU_BACKEND_UC STREQUAL "MIGRAPHX")
  # ONNX -> .mxr compiler (the MIGraphX counterpart of trtexec --saveEngine)
  add_executable(ffs_mx_build src/ffs_mx_build.cpp)
  target_compile_definitions(ffs_mx_build PRIVATE ${FFS_BACKEND_DEFS})
  target_link_libraries(ffs_mx_build ${FFS_BACKEND_LIBS})
  install(TARGETS ffs_mx_build RUNTIME DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})
endif()

install(DIRECTORY launch config DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION})
