cmake_minimum_required(VERSION 3.24)
project(cuda_ifd LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES "80;89;90")
endif()

add_library(cuda_ifd SHARED
  src/opls_vsgb.cu
  src/sasa_flex.cu
  src/glide_grid_dock.cu
  src/prime_refine.cu
  src/capi.cu
)

target_include_directories(cuda_ifd PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(cuda_ifd PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr -lineinfo>
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -fPIC>
)
set_target_properties(cuda_ifd PROPERTIES
  CUDA_SEPARABLE_COMPILATION ON
  POSITION_INDEPENDENT_CODE ON
)
