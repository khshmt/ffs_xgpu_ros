cmake_minimum_required(VERSION 3.10)
project(ffs_trt_ros LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(catkin REQUIRED COMPONENTS roscpp sensor_msgs message_filters cv_bridge)
find_package(OpenCV REQUIRED)
find_package(CUDA REQUIRED)   # legacy module: works with CMake 3.16 on Ubuntu 20.04

set(TENSORRT_ROOT "/home/hshmt/cpp_ws/libs/TensorRT-10.9.0.34.Linux.x86_64-gnu.cuda-12.8/TensorRT-10.9.0.34" CACHE PATH "TensorRT install root (optional)")
find_path(TENSORRT_INCLUDE_DIR NvInfer.h
  HINTS ${TENSORRT_ROOT}/include /usr/include/x86_64-linux-gnu /usr/include/aarch64-linux-gnu)
find_library(TENSORRT_LIB nvinfer
  HINTS ${TENSORRT_ROOT}/lib /usr/lib/x86_64-linux-gnu /usr/lib/aarch64-linux-gnu)
if(NOT TENSORRT_INCLUDE_DIR OR NOT TENSORRT_LIB)
  message(FATAL_ERROR "TensorRT not found; pass -DTENSORRT_ROOT=/path/to/TensorRT")
endif()

catkin_package()

include_directories(include ${catkin_INCLUDE_DIRS} ${OpenCV_INCLUDE_DIRS}
                    ${CUDA_INCLUDE_DIRS} ${TENSORRT_INCLUDE_DIR})

add_executable(ffs_node src/ffs_node.cpp)
target_link_libraries(ffs_node ${catkin_LIBRARIES} ${OpenCV_LIBS} ${TENSORRT_LIB} ${CUDA_LIBRARIES})

install(TARGETS ffs_node RUNTIME DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})
install(DIRECTORY launch config DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION})
