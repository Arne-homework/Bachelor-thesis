#ifndef PRATTSORT_PRATTSORT_STREAM_AWARE_SORTER_IMPLEMENTATION_HPP
#define PRATTSORT_PRATTSORT_STREAM_AWARE_SORTER_IMPLEMENTATION_HPP

#include <vector>
#include "prattsort/device_uptr.hpp"

namespace prattsort{

  /** @brief the namespace containing building blocks of a prattsort sorting algorithm
   *
   * Its not supposed to be accessed by users,
   *     but needs to be accessed by tests and benchmarks.
   */
  namespace internal{
    /** @brief defines a series of macro tiles.
     *
     *  The tiles are equally spaced.
     */
    struct MacroTileSeries{
      int first_tile_start;
      int tile_size;
      int tile_skip;
    };


    template<class value_t_ >
    device_uptr_t<value_t_>  sync_copy_to_device(
	const std::vector<value_t_>& list
    ){
      auto device_list_uptr = allocate_device_memory<value_t_>(list.size());
      cudaError_t err =cudaSuccess;
      err = cudaMemcpy(device_list_uptr.get(),
		       list.data(),
		       list.size()*sizeof(value_t_),
		       cudaMemcpyHostToDevice);

      if(err!=cudaSuccess){
	throw bad_cuda_copy();
      }
      return std::move(device_list_uptr);
    }



    template<class value_t_ >
    void sync_copy_from_device (
	device_uptr_t<value_t_>& device_list ,
	std::vector<value_t_>& host_list
    ){
      cudaError_t err = cudaMemcpy(host_list.data(),
				   device_list.get(),
				   host_list.size()*sizeof(value_t_),
				   cudaMemcpyDeviceToHost);
      if(err!=cudaSuccess){
	throw bad_cuda_copy();
      }
    }



    void sort_extracted_chain_simple_config(
	cudaStream_t steam,
	float * list_start,
	int list_size,
	int base_gap,
	int* relative_gaps,
	const int* relative_gaps_host,
	int nrelative_gaps,
	int nthreads_per_block,
	int nblocks
    );



    void sort_extracted_chain_galloping_kernel(
	cudaStream_t steam,
	float * list_start,
	int list_size,
	int base_gap,
	int* relative_gaps,
	const int* relative_gaps_host,
	int nrelative_gaps,
	int nthreads_per_block,
	int nblocks
    );



    void sort_extracted_chain_tiled_block_with_galloping_kernel(
	cudaStream_t stream,
	float * list_start,
	int list_size,
	int base_gap,
	int* relative_gaps,
	const int* relative_gaps_host,
	int nrelative_gaps,
	int nchains_per_block,
	int nthreads_per_chain,
	int nblocks
    );



    void sort_extracted_chain_tiled_block(
	cudaStream_t stream,
	float * list_start,
	int list_size,
	int base_gap,
	int* relative_gaps,
	const int* relative_gaps_host,
	int nrelative_gaps,
	int nchains_per_block,
	int nthreads_per_chain,
	int nblocks
    );


    namespace unbuffered_gaps{

      int  calculate_total_buffer_size_bytes(
	  int plow_footprint,
	  int nthreads_per_chain,
	  int nchains_per_block
      );



      int plow_footprint(
	  const int* relative_gaps,
	  int nrelative_gaps,
	  int nthreads_per_chain
      );



      void sort_plow_blocked_blocked(
	  cudaStream_t stream,
	  float* list_start,
	  int list_size,
	  int base_gap,
	  int* relative_gaps,
	  const int* relative_gaps_host,
	  int nrelative_gaps,
	  MacroTileSeries tile_series,
	  int chain_offset,
	  int nchains_per_block,
	  int nthreads_per_chain,
	  dim3 grid
      );



      void sort_plow_convex_convex(
	  cudaStream_t stream,
	  float* list_start,
	  int list_size,
	  int base_gap,
	  int* relative_gaps,
	  const int* relative_gaps_host,
	  int nrelative_gaps,
	  MacroTileSeries tile_series,
	  int chain_offset,
	  int nchains_per_block,
	  int nthreads_per_chain,
	  dim3 grid
      );

    } // namespace unbuffered_gaps

    namespace simple_configuration{
      int determine_convex_overlap(
	  const int* const host_gaps,
	  const int ngaps,
	  const int base_gap
      );

      int  calculate_total_buffer_size_bytes(
	  const int * relative_gaps,
	  int nrelative_gaps,
	  int nthreads_per_chain,
	  int nchains_per_block
      );



      int determine_dynamic_plow_footprint(
	  const int* relative_gaps,
	  int nrelative_gaps,
	  int nthreads_per_chain
      );



      void sort_plow_blocked_blocked(
	  cudaStream_t stream,
	  float* list_start,
	  int list_size,
	  int base_gap,
	  int* relative_gaps,
	  const int* relative_gaps_host,
	  int nrelative_gaps,
	  MacroTileSeries tile_series,
	  int chain_offset,
	  int nchains_per_block,
	  int nthreads_per_chain,
	  dim3 grid
      );



      void sort_plow_convex_convex(
	  cudaStream_t stream,
	  float* list_start,
	  int list_size,
	  int base_gap,
	  int* relative_gaps,
	  const int* relative_gaps_host,
	  int nrelative_gaps,
	  MacroTileSeries tile_series,
	  int chain_offset,
	  int nchains_per_block,
	  int nthreads_per_chain,
	  dim3 grid
      );

    } //namespace simple_configuration

    namespace galloping_kernels{

      int  calculate_total_buffer_size_bytes(
	  const int * relative_gaps,
	  int nrelative_gaps,
	  int nthreads_per_chain,
	  int nchains_per_block
      );



      int plow_footprint(
	  const int* relative_gaps,
	  int nrelative_gaps,
	  int nthreads_per_chain
      );



      void sort_plow_blocked_blocked(
	  cudaStream_t stream,
	  float* list_start,
	  int list_size,
	  int base_gap,
	  int* relative_gaps,
	  const int* relative_gaps_host,
	  int nrelative_gaps,
	  MacroTileSeries tile_series,
	  int chain_offset,
	  int nchains_per_block,
	  int nthreads_per_chain,
	  dim3 grid
      );



      void sort_plow_convex_convex(
	  cudaStream_t stream,
	  float* list_start,
	  int list_size,
	  int base_gap,
	  int* relative_gaps,
	  const int* relative_gaps_host,
	  int nrelative_gaps,
	  MacroTileSeries tile_series,
	  int chain_offset,
	  int nchains_per_block,
	  int nthreads_per_chain,
	  dim3 grid
      );

    } //namespace galloping_kernels

    namespace broken_plow{

      int determine_convex_overlap(
	  const int* const host_gaps,
	  const int ngaps,
	  const int base_gap
      );

      int  calculate_total_buffer_size_bytes(
	  const int * relative_gaps,
	  int nrelative_gaps,
	  int skip_gaps,
	  int nthreads_per_chain,
	  int nchains_per_block
      );



      int determine_dynamic_plow_footprint(
	  const int* relative_gaps,
	  int nrelative_gaps,
	  int gap_skip,
	  int nthreads_per_chain
      );



      void sort_plow_blocked_blocked(
	  cudaStream_t stream,
	  float* list_start,
	  int list_size,
	  int base_gap,
	  int* relative_gaps,
	  const int* relative_gaps_host,
	  int nrelative_gaps,
	  int gap_skip,
	  MacroTileSeries tile_series,
	  int chain_offset,
	  int nchains_per_block,
	  int nthreads_per_chain,
	  dim3 grid
      );



      void sort_plow_convex_convex(
	  cudaStream_t stream,
	  float* list_start,
	  int list_size,
	  int base_gap,
	  int* relative_gaps,
	  const int* relative_gaps_host,
	  int nrelative_gaps,
	  int gap_skip,
	  MacroTileSeries tile_series,
	  int chain_offset,
	  int nchains_per_block,
	  int nthreads_per_chain,
	  dim3 grid
      );

    } //namespace simple_configuration

    namespace lifted_gaps{

      int determine_convex_overlap(
	  const int* const host_gaps,
	  const int ngaps,
	  const int base_gap
      );

      int  calculate_total_buffer_size_bytes(
	  const int * relative_gaps,
	  int nrelative_gaps,
	  int nthreads_per_chain,
	  int nchains_per_block
      );

      int determine_dynamic_plow_footprint(
	  const int* relative_gaps,
	  int nrelative_gaps,
	  int nthreads_per_chain
      );



      void sort_plow_blocked_blocked(
	  cudaStream_t stream,
	  float* list_start,
	  int list_size,
	  int base_gap,
	  int* relative_gaps,
	  const int* relative_gaps_host,
	  int nrelative_gaps,
	  MacroTileSeries tile_series,
	  int chain_offset,
	  int nchains_per_block,
	  int nthreads_per_chain,
	  dim3 grid
      );



      void sort_plow_convex_convex(
	  cudaStream_t stream,
	  float* list_start,
	  int list_size,
	  int base_gap,
	  int* relative_gaps,
	  const int* relative_gaps_host,
	  int nrelative_gaps,
	  MacroTileSeries tile_series,
	  int chain_offset,
	  int nchains_per_block,
	  int nthreads_per_chain,
	  dim3 grid
      );

    } //namespace lifted_gaps

    namespace lifted_galloping_kernels{

      int determine_convex_overlap(
	  const int* const host_gaps,
	  const int ngaps,
	  const int base_gap
      );

      int  calculate_total_buffer_size_bytes(
	  const int * relative_gaps,
	  int nrelative_gaps,
	  int nthreads_per_chain,
	  int nchains_per_block
      );

      int determine_dynamic_plow_footprint(
	  const int* relative_gaps,
	  int nrelative_gaps,
	  int nthreads_per_chain
      );



      void sort_plow_blocked_blocked(
	  cudaStream_t stream,
	  float* list_start,
	  int list_size,
	  int base_gap,
	  int* relative_gaps,
	  const int* relative_gaps_host,
	  int nrelative_gaps,
	  MacroTileSeries tile_series,
	  int chain_offset,
	  int nchains_per_block,
	  int nthreads_per_chain,
	  dim3 grid
      );



      void sort_plow_convex_convex(
	  cudaStream_t stream,
	  float* list_start,
	  int list_size,
	  int base_gap,
	  int* relative_gaps,
	  const int* relative_gaps_host,
	  int nrelative_gaps,
	  MacroTileSeries tile_series,
	  int chain_offset,
	  int nchains_per_block,
	  int nthreads_per_chain,
	  dim3 grid
      );

    } //namespace lifted_galloping_kernels

    namespace interleaved_lifted_galloping_kernels{

      int determine_convex_overlap(
	  const int* const host_gaps,
	  const int ngaps,
	  const int base_gap
      );

      int  calculate_total_buffer_size_bytes(
	  const int * relative_gaps,
	  int nrelative_gaps,
	  int nthreads_per_chain,
	  int nchains_per_block
      );

      int determine_dynamic_plow_footprint(
	  const int* relative_gaps,
	  int nrelative_gaps,
	  int nthreads_per_chain
      );



      void sort_plow_blocked_blocked(
	  cudaStream_t stream,
	  float* list_start,
	  int list_size,
	  int base_gap,
	  int* relative_gaps,
	  const int* relative_gaps_host,
	  int nrelative_gaps,
	  MacroTileSeries tile_series,
	  int chain_offset,
	  int nchains_per_block,
	  int nthreads_per_chain,
	  dim3 grid
      );



      void sort_plow_convex_convex(
	  cudaStream_t stream,
	  float* list_start,
	  int list_size,
	  int base_gap,
	  int* relative_gaps,
	  const int* relative_gaps_host,
	  int nrelative_gaps,
	  MacroTileSeries tile_series,
	  int chain_offset,
	  int nchains_per_block,
	  int nthreads_per_chain,
	  dim3 grid
      );

    } //namespace interleaved_lifted_galloping_kernels

    namespace async_interleaved_lifted_galloping_kernels{

      int determine_convex_overlap(
	  const int* const host_gaps,
	  const int ngaps,
	  const int base_gap
      );

      int  calculate_total_buffer_size_bytes(
	  const int * relative_gaps,
	  int nrelative_gaps,
	  int nthreads_per_chain,
	  int nchains_per_block
      );

      int determine_dynamic_plow_footprint(
	  const int* relative_gaps,
	  int nrelative_gaps,
	  int nthreads_per_chain
      );



      void sort_plow_blocked_blocked(
	  cudaStream_t stream,
	  float* list_start,
	  int list_size,
	  int base_gap,
	  int* relative_gaps,
	  const int* relative_gaps_host,
	  int nrelative_gaps,
	  MacroTileSeries tile_series,
	  int chain_offset,
	  int nchains_per_block,
	  int nthreads_per_chain,
	  dim3 grid
      );



      void sort_plow_convex_convex(
	  cudaStream_t stream,
	  float* list_start,
	  int list_size,
	  int base_gap,
	  int* relative_gaps,
	  const int* relative_gaps_host,
	  int nrelative_gaps,
	  MacroTileSeries tile_series,
	  int chain_offset,
	  int nchains_per_block,
	  int nthreads_per_chain,
	  dim3 grid
      );

    } //namespace async_interleaved_lifted_galloping_kernels

  } // namespace internal
} // namespace prattsort

#endif
