cmake_minimum_required(VERSION 3.24)

# Allow unsupported VS compilers for CUDA (needed for VS 2026)
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -allow-unsupported-compiler")

# Help CMake find CUDA if CUDA_PATH is set
if(DEFINED CUDA_PATH)
  set(CMAKE_CUDA_COMPILER "${CUDA_PATH}/bin/nvcc.exe")
  set(CUDAToolkit_ROOT "${CUDA_PATH}")
  list(APPEND CMAKE_PREFIX_PATH "${CUDA_PATH}")
endif()

project(virtual_goniometer LANGUAGES CXX CUDA)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---- User sets this when configuring (see build commands below)
# OptiX_ROOT should contain include/ and lib64/
if(NOT DEFINED OptiX_ROOT)
  message(FATAL_ERROR "Set -DOptiX_ROOT=... to your OptiX SDK path")
endif()

# Find nlohmann/json via package manager (vcpkg/conan) or provide include path yourself
find_package(nlohmann_json CONFIG REQUIRED)

add_executable(virtual_goniometer src/virtual_goniometer_gpu_nvrtc.cu)

# OptiX headers (OptiX 7+ is header-only, loads driver at runtime)
target_include_directories(virtual_goniometer PRIVATE "${OptiX_ROOT}/include")

# Link CUDA runtime + NVRTC (no optix.lib needed - it's header-only)
target_link_libraries(virtual_goniometer PRIVATE
  nlohmann_json::nlohmann_json
  cuda
  nvrtc
)

# Windows: need driver API lib
if (WIN32)
  target_link_libraries(virtual_goniometer PRIVATE cuda)
endif()
