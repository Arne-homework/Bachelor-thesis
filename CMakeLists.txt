cmake_minimum_required(VERSION 3.10)

project(CUDA_prattsort LANGUAGES C CXX CUDA)

find_package(CUDAToolkit REQUIRED)
find_package(Catch2 3 REQUIRED)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)


set(CMAKE_CUDA_FLAGS_DEBUG "-g -G")
set(CMAKE_CUDA_ARCHITECTURES  60 61 )

add_library(range_v3 INTERFACE IMPORTED)
set_target_properties(range_v3 PROPERTIES 
    INTERFACE_INCLUDE_DIRECTORIES "${PROJECT_SOURCE_DIR}/range-v3/include")




# These tests can use the Catch2-provided main
add_executable(tests tests/test.cpp
		     tests/basic_sort_test.cpp
		     tests/serial_sorter_implementation.cpp
		     src/basic_sort.cu
		     src/optimized_sort.cpp
		     src/serial_sorter_implementation.cu
		     test_utility/fill_sort.cpp
                     )
target_compile_options(tests PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:
                       --generate-line-info
                       >)
		       
target_include_directories(tests PUBLIC include)

target_link_libraries(tests PRIVATE Catch2::Catch2WithMain)

target_link_libraries(tests PRIVATE range_v3)
