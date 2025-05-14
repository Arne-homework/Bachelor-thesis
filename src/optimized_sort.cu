#include <stdio.h>

#include <iostream>
#include <vector>
#include <array>
#include <cuda_runtime.h>
#include <memory>


#include "prattsort/optimized_sort.hpp"
#include "prattsort/exception.hpp"


namespace prattsort{
  template<class value_t>
  struct DeviceMemoryFreer{
    void operator()(value_t* ptr) {
      cudaError_t err = cudaFree(ptr);
      //      if (err!= cudaSuccess){
      // throw bad_device_dealloc();
      // }
    }
    
  };


  
  // using a custom unique pointer to automatically
  // free device allocated memory
  template<class value_t>
  using device_uptr_t =  std::unique_ptr<value_t, DeviceMemoryFreer<value_t>>;



  // function to allocate memory on the device
  template<class value_t>
  device_uptr_t<value_t> allocate_device_memory2(int n_elements){
    value_t *device_memory = NULL;
    cudaError_t err = cudaMalloc((void **)&device_memory
				 , n_elements*sizeof(value_t));
    
    if (err != cudaSuccess) {
      throw bad_device_alloc();
    }
    return device_uptr_t<value_t>(device_memory);
  };



  //// compare and exchange on the device
  void __device__ device_compare_exchange_kernel(float* lower, float* higher){
    if(*lower > *higher ){
      float tmp = *lower ;
      *lower = *higher   ;
      *higher = tmp      ;
    }
  }



  //// sort an extracted subsequence by a specific gap
  void __device__ device_sort_extracted_subsequence_by_gap(float* list,
							   int gap,
							   int nelements_in_sequence,
							   int nmax_elements_in_sequence){
    for(int ice = 0; ice < nmax_elements_in_sequence-gap; ice++ ){
      if (ice+gap <nelements_in_sequence){
	device_compare_exchange_kernel(list+ice, list+ice+gap);
      }
    }
  }



  //// sort an extracted subsequence
  void __global__ sort_extracted_subsequence(float* list,
					     int list_size,
					     int*gaps,
					     int ngaps,
					     int nsequences){
    int threadid = threadIdx.x + blockDim.x*blockIdx.x; // the id of the current
    int in_block_id =threadIdx.x ;
    // int block_size =  blockDim.x ; // the number of threads in a block
    // we use shared memory as a manually managed buffer
    extern __shared__ float buffer[];
    if(threadid < nsequences){
      int nmax_elements_in_sequence = (list_size+nsequences-1)/nsequences; // maximum number of elements any thread can have in the sequence
      // each thread has a dedicated area in the buffer.
      // the start of each area is at a multiple of 33 (number of banks+1)
      // to avoid bank conflicts
      int in_buffer_offset = ((nmax_elements_in_sequence +33-1)/33)*33*in_block_id;
      int nelements_in_sequence = 0;
      //load the elements into buffer
      for (int i =0 ; i< nmax_elements_in_sequence; i++){
	int src = i*nsequences+threadid;
	if(src <  list_size){
	  nelements_in_sequence ++;
	  int dst = in_buffer_offset + i;
	  buffer[dst] = list[src]; // copy element from memory into shared memory	  
	}
      }

      for (int i=0; i < ngaps; i++){
	device_sort_extracted_subsequence_by_gap(buffer+in_buffer_offset,
			   gaps[i],
			   nelements_in_sequence,
			   nmax_elements_in_sequence);
      } 
      
      for (int i =0 ; i< nmax_elements_in_sequence; i++){
	int dst = i*nsequences+threadid;
	if(dst <  list_size){
	  int src = in_buffer_offset + i;
	  list[dst] = buffer[src]; // copy element from shared memory intoglobal memory	  
	}
      }
    }
  }


  
   __device__  int calculate_plow_footprint(int*gaps, int ngaps ){
     
    int total = 0;
    for (int igap=0; igap < ngaps; igap++){
      total += gaps[igap];
    }
    return total;
  }


  void __device__ load_element(float ** list_next_load,
		       int base_gap,
		       float * buffer,
		       int* isection_next_load,
		       int section_length){
    *(buffer + *isection_next_load) = **list_next_load;
    *list_next_load  = *list_next_load+base_gap;
    *isection_next_load = (*isection_next_load+1)% section_length;
  }


  
  void __device__ store_element(float ** list_next_unload,
				int base_gap,
				float * buffer,
				int* isection_next_unload,
				int section_length){
    **list_next_unload = *(buffer + *isection_next_unload) ;
    *list_next_unload  = *list_next_unload+base_gap;
    *isection_next_unload = (*isection_next_unload+1)% section_length;
  }


  
  void __device__ multiple_ce(float * buffer,
			      int* isection_next_load,
			      int section_length,
			      int* gaps,
			      int ngaps
			      ){
    int upper_offset = (*isection_next_load+section_length-1)%section_length;
    for(int igap=0; igap < ngaps; igap++){
      int lower_offset = (upper_offset+section_length-gaps[igap])%section_length;
      device_compare_exchange_kernel(buffer+lower_offset, buffer+upper_offset);
      upper_offset = lower_offset;
    }
  }



  void __device__ start_convex(float ** list_next_load,
			       float ** list_next_unload,
			       int base_gap,
			       int * gaps, // we assume that gaps are ordered first to base_gap
			       int   ngaps,
			       float * buffer,
			       int * isection_next_load,
			       int * isection_next_unload,
			       int section_length){
    if(ngaps>0){
      for(int i=0; i<gaps[0] ; i++){
	load_element(list_next_load, base_gap, buffer, isection_next_load, section_length);
      }
      for(int imax_gap=1; imax_gap<ngaps; imax_gap++){
	for(int i=0; i<gaps[imax_gap-1]; i++){
	  load_element(list_next_load, base_gap, buffer, isection_next_load, section_length);
	  multiple_ce( buffer, isection_next_load, section_length, gaps, imax_gap);

	  store_element(list_next_unload, base_gap, buffer, isection_next_unload, section_length);
	   
	}
	for(int i=0; i<gaps[imax_gap]; i++){
	  load_element(list_next_load, base_gap, buffer, isection_next_load, section_length);
	  multiple_ce( buffer, isection_next_load, section_length, gaps, imax_gap);

	   
	}
      }
    }
  }


  
  void __device__ advance_plow(float ** list_next_load,
			       float ** list_next_unload,
			       int base_gap,
			       int * gaps, // we assume that gaps are ordered first to base_gap
			       int   ngaps,
			       float * buffer,
			       int * isection_next_load,
			       int * isection_next_unload,
			       int section_length){
    load_element(list_next_load, base_gap, buffer, isection_next_load, section_length);
    multiple_ce(buffer, isection_next_load,section_length, gaps, ngaps);
    store_element(list_next_unload, base_gap, buffer, isection_next_unload, section_length);
  }

  void __device__ end_convex(float ** list_next_load,
			       float ** list_next_unload,
			       int base_gap,
			       int * gaps, // we assume that gaps are ordered first to base_gap
			       int   ngaps,
			       float * buffer,
			       int * isection_next_load,
			       int * isection_next_unload,
			       int section_length,
			       int plow_length){
    for(int i=0; i<plow_length; i++){
      store_element(list_next_unload,
		    base_gap,
		    buffer,
		    isection_next_unload,
		    section_length);
    }
  }



  void __global__ sort_large_plow_convex_convex(float* list,
						int* macro_tile_start_offsets, // offset of the start of the macro_tile in list
						// convex algorithms access the list well outside the start of the macro tile.
						int* macro_tile_end_offsets,
						int max_macro_tile_length_micro_tiles,
						int  base_gap,
						int* gaps,
						int  ngaps
				  ){
    
    extern __shared__ float buffer [];
    //    int  min_buffer_per_thread = calculate_require_buffer_size_for_plow(gaps, ngaps);
    int imacro_tile = blockIdx.y; //index of the macro_tile this thread block is assigned to. 
    int ithread = threadIdx.x + blockDim.x*blockIdx.x; // index of the thread in the micro tile
    int ithread_in_block = threadIdx.x; // index of the thread in the block.
    int start_offset = macro_tile_start_offsets[imacro_tile]+ithread; // start offset of the macro_tile 

    //    int end_offset = macro_tile_end_offsets[imacro_tile];// end offset of the macro_tile 
    
    if(ithread<base_gap){
      int plow_footprint = calculate_plow_footprint(gaps,ngaps); // footprint of the plow in cache.

      // as the plow is advanced by first loading a new element,
      // the needed size in buffer is one larger than the plow footprint
      int required_section_size = plow_footprint+1;
      int buffer_section_size = ((required_section_size + 32 - 1)/32)*32 +1; // the buffer is split into section (1 section per thread)
      // to avoid bank conflicts we make sure we round up to the next multiple of the number of banks (32)
      // and then add 1
      float* section_base     =  buffer+ buffer_section_size*ithread_in_block;
      int ibuffer_next_unload = 0;
      int ibuffer_next_load   = 0;
 
      float* list_next_unload = (list
				 +start_offset
				 +ithread
				 -(plow_footprint-gaps[ngaps-1])*base_gap
				 ); 
      float* list_next_load = list_next_unload;
      
      start_convex(&list_next_load,
		   &list_next_unload,
		   base_gap,
		   gaps,
		   ngaps,
		   section_base,
		   &ibuffer_next_load,
		   &ibuffer_next_unload,
		   buffer_section_size);
      for (int istep=0; istep < max_macro_tile_length_micro_tiles ; istep++){
	  advance_plow(&list_next_load,
		       &list_next_unload,
		       base_gap,
		       gaps,
		       ngaps,
		       section_base,
		       &ibuffer_next_load,
		       &ibuffer_next_unload,
		       buffer_section_size);
      }
      end_convex(&list_next_load,
		 &list_next_unload,
		 base_gap,
		 gaps,
		 ngaps,
		 section_base,
		 &ibuffer_next_load,
		 &ibuffer_next_unload,
		 buffer_section_size,
		 plow_footprint);


      
    }
  }



  void OptimizedSorter::sort_large_plow_convex_convex_m(float* list,
							int list_size,
							int base_gap,
							std::vector<int>& gaps,
							std::vector<int>& macro_tile_starts,
							std::vector<int>& macro_tile_ends,
							int max_macro_tile_length_micro_tiles,
							int nthreads_per_block,
							int shared_memory
							){
    int nblocks = (base_gap+nthreads_per_block-1)/nthreads_per_block;
    auto device_macro_tile_start_offsets_uptr = allocate_device_memory2<int>(macro_tile_starts.size());
    auto device_macro_tile_end_offsets_uptr = allocate_device_memory2<int>(macro_tile_ends.size());
    auto device_gap_list_uptr = allocate_device_memory2<int>(gaps.size());
    cudaError_t err;
    err = cudaMemcpy(device_gap_list_uptr.get(), gaps.data(), gaps.size()*sizeof(int), cudaMemcpyHostToDevice);

    if (err != cudaSuccess) {
      throw bad_cuda_copy();
    }
    err = cudaMemcpy(device_macro_tile_start_offsets_uptr.get(), macro_tile_starts.data(), macro_tile_starts.size()*sizeof(int), cudaMemcpyHostToDevice);

    if (err != cudaSuccess) {
      throw bad_cuda_copy();
    }
    err = cudaMemcpy(device_macro_tile_end_offsets_uptr.get(), macro_tile_ends.data(), macro_tile_ends.size()*sizeof(int), cudaMemcpyHostToDevice);

    if (err != cudaSuccess) {
      throw bad_cuda_copy();
    }
   
    sort_large_plow_convex_convex<<<nblocks,
      nthreads_per_block,
      shared_memory
      >>>(list,
	  device_macro_tile_start_offsets_uptr.get(),
	  device_macro_tile_end_offsets_uptr.get(),
	  max_macro_tile_length_micro_tiles,
	  base_gap,
	  device_gap_list_uptr.get(),
	  gaps.size()
	  );

  }


  
  void OptimizedSorter::sort_extracted_subsequence_m(float* list,
						     int size,
						     int base_gap,
						     std::vector<int>& gaps,
						     int nthreads_per_block,
						     int shared_memory){
    auto device_gap_list_uptr = allocate_device_memory2<int>(gaps.size());
    int nblocks = (base_gap+nthreads_per_block-1)/nthreads_per_block;
    cudaError_t err = cudaMemcpy(device_gap_list_uptr.get(), gaps.data(), gaps.size()*sizeof(int), cudaMemcpyHostToDevice);

    if (err != cudaSuccess) {
      throw bad_cuda_copy();
    }

    sort_extracted_subsequence<<<nblocks,
      nthreads_per_block,
      shared_memory
      >>>(list,
	  size,
	  device_gap_list_uptr.get(),
	  gaps.size(),
	  base_gap);

  }


  
  void OptimizedSorter::sort_internal_GF_GTX_1060_1000000(float* list,
							  int size){


    {
      std::vector<int> gaps{9,12,6,3,16,8,4,2,1};
      sort_extracted_subsequence_m(list,
				   size,
				   3*3*3*3*3 * 3*3*3*3*3 * 3,
				   gaps,
				   128,
				   48*1024);
    }
    /*{
      std::vector<int> gaps{9,12,6,3,16,8,4,2,1};
      sort_extracted_subsequence_m(list,
				   size,
				   3*3*3*3*3 * 3*3*3*3*3 * 3,
				   gaps,
				   128,
				   48*1024);
				   }*/
  }


  
  void OptimizedSorter::sort_internal_GF_GTX_1060_1000(float* list, int size){

    {
      std::vector<int> gaps{32,16,24,8,36,12,4,18,6,2,27,9,3,1};
      sort_extracted_subsequence_m(list,
				   size,
				   27,
				   gaps,
				   32,
				   48*1024);
    }
    {
      std::vector<int> gaps{16,8,4,2,1};
      sort_extracted_subsequence_m(list,
				   size,
				   36,
				   gaps,
				   64,
				   48*1024);
    }
    {
       std::vector<int> gaps{24,12,6,3,16,8,4,2,1};
      sort_extracted_subsequence_m(list,
				   size,
				   32,
				   gaps,
				   32,
				   48*1024);
    }
  }



  void OptimizedSorter::sort_internal_GF_GTX_1060_30(float* list, int size){

    {
      std::vector<int> gaps{27,18,9,24,12,6,16,8,4};
      int base_gap=1;
      sort_extracted_subsequence_m(list,
				   size,
				   base_gap,
				   gaps,
				   32,
				   48*1024);
    }
    {
      std::vector<int> gaps{3,2,1};
      std::vector<int> macro_tile_starts{10};
      std::vector<int> macro_tile_ends{20};
      int macro_tile_length = 10;
      int base_gap = 1;
      sort_large_plow_convex_convex_m(list,
				      size,
				      base_gap,
				      gaps,
				      macro_tile_starts,
				      macro_tile_ends,
				      macro_tile_length,
				      32,
				      48*1024);
    }
    
  }

      
  
  void OptimizedSorter::sort_internal(float* device_list, int size){
    if(size == 30){
      sort_internal_GF_GTX_1060_30(device_list,30);
    }else if(size == 1000){
      sort_internal_GF_GTX_1060_1000(device_list, 1000);
    }else if (size == 1000000){
      sort_internal_GF_GTX_1060_1000000(device_list, 1000000);
    } else {
      throw unhandled_size();
    }

  }
  


  void OptimizedSorter::sort(std::vector<float>& host_list){
    // contains the code to 
    auto device_list_uptr = allocate_device_memory2<float>(host_list.size()*sizeof(float));

    cudaError_t err = cudaSuccess;
    
    err = cudaMemcpy(device_list_uptr.get(), host_list.data(), host_list.size()*sizeof(float), cudaMemcpyHostToDevice);

    if (err != cudaSuccess) {
      throw bad_cuda_copy();
    }
    
    this->sort_internal(device_list_uptr.get(), host_list.size());

    err = cudaMemcpy(host_list.data(),
		     device_list_uptr.get(),
		     host_list.size() *sizeof(float),
		     cudaMemcpyDeviceToHost);

    if (err != cudaSuccess) {
      throw bad_cuda_copy();
    }

  }

  
}
    
