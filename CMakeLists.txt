cmake_minimum_required(VERSION 3.24)
project(lumen VERSION 1.0.0 DESCRIPTION "LLM inference engine in modern C++ with a CUDA backend" LANGUAGES CXX)

option(LUMEN_BUILD_TESTS "Build the unit tests" ON)
option(LUMEN_BUILD_APPS "Build the lumen command-line program" ON)
option(LUMEN_SANITIZE "Build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(LUMEN_WERROR "Treat compiler warnings as errors" OFF)
option(LUMEN_CUDA "Build the CUDA backend (needs the CUDA toolkit)" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(Threads REQUIRED)

add_library(lumen
  src/backend.cpp
  src/config.cpp
  src/generate.cpp
  src/mapped_file.cpp
  src/model.cpp
  src/quant.cpp
  src/sampler.cpp
  src/thread_pool.cpp
  src/tokenizer.cpp
  src/cpu/cpu_backend.cpp
)
add_library(lumen::lumen ALIAS lumen)
target_include_directories(lumen PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(lumen PUBLIC Threads::Threads)
target_compile_features(lumen PUBLIC cxx_std_20)

set(LUMEN_WARNINGS -Wall -Wextra -Wpedantic -Wshadow -Wnon-virtual-dtor -Wold-style-cast)
if(LUMEN_WERROR)
  list(APPEND LUMEN_WARNINGS -Werror)
endif()
target_compile_options(lumen PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${LUMEN_WARNINGS}>")

if(LUMEN_CUDA)
  # 75 = Turing (T4). Override with -DCMAKE_CUDA_ARCHITECTURES=...
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75)
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  # The kernels are C++17; the Backend class that calls them (cuda_backend.cpp) is C++20.
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  target_sources(lumen PRIVATE src/cuda/cuda_backend.cpp src/cuda/cuda_kernels.cu)
  # The target already exists, so it did not pick up CMAKE_CUDA_ARCHITECTURES at creation.
  set_target_properties(lumen PROPERTIES CUDA_STANDARD 17 CUDA_RUNTIME_LIBRARY Shared
                                         CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
  target_link_libraries(lumen PUBLIC CUDA::cudart)
  target_compile_definitions(lumen PUBLIC LUMEN_HAS_CUDA)
endif()

if(LUMEN_SANITIZE)
  target_compile_options(lumen PUBLIC "$<$<COMPILE_LANGUAGE:CXX>:-fsanitize=address,undefined;-fno-omit-frame-pointer>")
  target_link_options(lumen PUBLIC -fsanitize=address,undefined)
endif()

if(LUMEN_BUILD_APPS)
  add_executable(lumen-cli apps/lumen_cli.cpp)
  set_target_properties(lumen-cli PROPERTIES OUTPUT_NAME lumen)
  target_link_libraries(lumen-cli PRIVATE lumen)
  target_compile_options(lumen-cli PRIVATE ${LUMEN_WARNINGS})

  add_executable(lumen-bench apps/lumen_bench.cpp)
  target_link_libraries(lumen-bench PRIVATE lumen)
  target_compile_options(lumen-bench PRIVATE ${LUMEN_WARNINGS})
endif()

if(LUMEN_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
