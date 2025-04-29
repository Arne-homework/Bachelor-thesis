cmake_minimum_required(VERSION 3.10)

project(CUDA_prattsort LANGUAGES C CXX CUDA)

find_package(CUDAToolkit REQUIRED)
find_package(Catch2 3 REQUIRED)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)


set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

set(CMAKE_CUDA_ARCHITECTURES 50 52 60 61 70 72 75 80 86 87 89 90 )




# These tests can use the Catch2-provided main
add_executable(tests src/basic_sort.cu
		     tests/test.cpp
		     tests/basic_sort_test.cpp
                     )

target_include_directories(tests PRIVATE include)

target_link_libraries(tests PRIVATE Catch2::Catch2WithMain)
