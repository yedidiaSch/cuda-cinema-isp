cmake_minimum_required(VERSION 3.18)
project(gpu_lab LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)   # timings are meaningless in Debug
endif()

# GPU architecture. node_run.sh passes the exact one of the cloud GPU (e.g. 86 for A10).
# Default = a few common ones so a local compile-only build checks all of them:
#   75 = T4 (Colab)   80 = A100   86 = A10/RTX30   87 = Jetson Orin   89 = L4/RTX40   90 = H100
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 75 86 89)
endif()

# GPU smoke test. Needs only CUDA.
add_executable(hello_gpu src/hello_gpu.cu)
target_include_directories(hello_gpu PRIVATE src)
target_compile_options(hello_gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

# Everything else needs OpenCV (TIFF loading, PNG saving, reference ISP). Optional, so hello_gpu
# still builds on a machine where OpenCV is missing.
find_package(OpenCV QUIET COMPONENTS core imgproc imgcodecs)
if(NOT OpenCV_FOUND)
  # Fallback: the per-module packages (libopencv-core-dev etc., used on the cloud node) ship
  # headers + libraries but not OpenCVConfig.cmake, which only comes with libopencv-dev.
  find_path(OpenCV_INCLUDE_DIRS opencv2/core.hpp PATH_SUFFIXES opencv4)
  find_library(OPENCV_CORE_LIB opencv_core)
  find_library(OPENCV_IMGPROC_LIB opencv_imgproc)
  find_library(OPENCV_IMGCODECS_LIB opencv_imgcodecs)
  if(OpenCV_INCLUDE_DIRS AND OPENCV_CORE_LIB AND OPENCV_IMGPROC_LIB AND OPENCV_IMGCODECS_LIB)
    set(OpenCV_FOUND TRUE)
    set(OpenCV_LIBS ${OPENCV_IMGCODECS_LIB} ${OPENCV_IMGPROC_LIB} ${OPENCV_CORE_LIB})
    message(STATUS "OpenCV found without CMake config: ${OpenCV_INCLUDE_DIRS}")
  endif()
endif()
if(NOT OpenCV_FOUND)
  message(WARNING "OpenCV not found: building hello_gpu only (debayer skipped)")
  return()
endif()

# Shared helpers (file I/O, PSNR) - plain C++, no CUDA.
add_library(common STATIC src/raw_io.cpp src/eval.cpp)
target_include_directories(common PUBLIC src ${OpenCV_INCLUDE_DIRS})
target_link_libraries(common PUBLIC ${OpenCV_LIBS})

# Stage 1: debayer on the GPU.
add_executable(debayer src/main_debayer.cpp src/debayer.cu)
target_link_libraries(debayer PRIVATE common)
target_compile_options(debayer PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

# Stage 2: cinema color path (LogC3, 3D LUT). The harness is a .cu file so its CPU reference check
# can call the same host+device functions as the kernel.
add_executable(cinema src/main_cinema.cu src/cinema.cu)
target_link_libraries(cinema PRIVATE common)
target_compile_options(cinema PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

# Stage 3: temporal NR quality check (CPU only: simulated noise on CRVD, ghosting check).
add_executable(nr_eval src/main_nr_eval.cpp)
target_link_libraries(nr_eval PRIVATE common)
