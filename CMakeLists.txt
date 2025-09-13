cmake_minimum_required(VERSION 3.10)

project(CUDA_prattsort LANGUAGES C CXX CUDA)

find_package(CUDAToolkit REQUIRED)
find_package(Catch2 3 REQUIRED)
find_package(benchmark REQUIRED)


set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)


set(CMAKE_CUDA_ARCHITECTURES  60 61 )

add_library(range_v3 INTERFACE IMPORTED)
set_target_properties(range_v3 PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "${PROJECT_SOURCE_DIR}/range-v3/include")


add_library(prattsort STATIC
                     src/basic_sort.cu
		     src/stream_aware_sorting_extracted_chain.cu
		     src/stream_aware_sorting_plow_unbuffered_gaps.cu
		     src/stream_aware_sorting_plow_simple_configuration.cu
		     src/stream_aware_sorting_plow_galloping_kernels.cu
		     src/stream_aware_sorting_plow_broken_plow.cu
		     src/stream_aware_sorting_plow_lifted_gaps.cu
		     src/stream_aware_sorting_plow_lifted_galloping_kernels.cu
		     src/stream_aware_sorting_plow_interleaved_lifted_galloping_kernels.cu
		     src/stream_aware_sorting_plow_async_interleaved_lifted_galloping_kernels.cu
		     )

if (CMAKE_BUILD_TYPE STREQUAL "Release")
   target_compile_options(prattsort PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:
                       --generate-line-info
                       >)
endif()

if (CMAKE_BUILD_TYPE STREQUAL "Debug")
   target_compile_options(prattsort PRIVATE  $<$<COMPILE_LANGUAGE:CUDA>:
                       --device-debug
                       >)
endif()

target_include_directories(prattsort PUBLIC include)

# These tests can use the Catch2-provided main
add_executable(tests tests/basic_sort_test.cpp
		     tests/stream_aware_sorting_extracted_chain.cpp
		     tests/stream_aware_sorting_plow_simple_configuration.cpp
		     tests/stream_aware_sorting_plow_unbuffered_gaps.cpp
		     tests/stream_aware_sorting_plow_galloping_kernels.cpp
		     tests/stream_aware_sorting_plow_broken_plow.cpp
		     tests/stream_aware_sorting_plow_lifted_gaps.cpp
		     tests/stream_aware_sorting_plow_lifted_galloping_kernels.cpp
		     tests/stream_aware_sorting_plow_interleaved_lifted_galloping_kernels.cpp
		     test_utility/fill_sort.cpp
                     )


target_link_libraries(tests PRIVATE prattsort)

target_link_libraries(tests PRIVATE Catch2::Catch2WithMain)

target_link_libraries(tests PRIVATE range_v3)

add_executable(benchmarks bench/first.cpp
		     	  bench/stream_aware_sorting.cpp
		     	  bench/stream_aware_sorting_plow.cpp
		     	  test_utility/fill_sort.cpp
                     )



target_link_libraries(benchmarks PRIVATE prattsort)

target_link_libraries(benchmarks PRIVATE range_v3)

target_link_libraries(benchmarks PRIVATE benchmark::benchmark)
