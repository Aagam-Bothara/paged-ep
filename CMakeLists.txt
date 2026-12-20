cmake_minimum_required(VERSION 3.25)
project(paged_ep LANGUAGES CXX)     # CXX only, CUDA is added conditionally below

# User switch: what the user WANTS. Override with -DPAGED_EP_ENABLE_CUDA=OFF.
option(PAGED_EP_ENABLE_CUDA "Build CUDA targets if a CUDA compiler is found" ON)

# Result: what we actually GOT. Later CUDA targets check this.
set(PAGED_EP_HAS_CUDA OFF)
if(PAGED_EP_ENABLE_CUDA)
  include(CheckLanguage)
  check_language(CUDA)              # never fails; sets CMAKE_CUDA_COMPILER if found
  if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    set(PAGED_EP_HAS_CUDA ON)
    message(STATUS "paged-ep: CUDA ${CUDAToolkit_VERSION} found")
  else()
    message(STATUS "paged-ep: no CUDA compiler found, building host-only")
  endif()
else()
  message(STATUS "paged-ep: CUDA disabled by option, building host-only")
endif()

# Host-only core library: must never include CUDA headers (CI has no GPU).
add_library(paged_ep_host STATIC src/version.cpp)
target_compile_features(paged_ep_host PUBLIC cxx_std_20)
target_include_directories(paged_ep_host PUBLIC include)


# Warnings for our own code only (PRIVATE: not forced onto anyone linking us).
if(NOT MSVC)
  target_compile_options(paged_ep_host PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_library(paged_ep_nvtx INTERFACE)
if (PAGED_EP_HAS_CUDA)
target_compile_definitions(paged_ep_nvtx INTERFACE PAGED_EP_HAS_NVTX)
target_link_libraries(paged_ep_nvtx INTERFACE CUDA::nvtx3)
endif()



# Tests
enable_testing()
add_executable(test_smoke tests/test_smoke.cpp)
target_link_libraries(test_smoke PRIVATE paged_ep_host paged_ep_nvtx)
add_test(NAME smoke COMMAND test_smoke)

