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

  
  // using a custom unique pointer to automatically free
  template<class value_t>
  using device_uptr_t =  std::unique_ptr<value_t, DeviceMemoryFreer<value_t>>;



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



  void __device__ device_compare_exchange_kernel(float* lower, float* higher){
    if(*lower > *higher ){
      float tmp = *lower ;
      *lower = *higher   ;
      *higher = tmp      ;
    }
  }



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


  void OptimizedSorter::sort_internal_GF_GTX_1060_1000000(float*list, int size){

    constexpr int nthreads_per_block =  256;
    constexpr int base_gap = 3*3*3*3*3 * 3*3*3*3*3 * 3;

    constexpr int nblocks = (base_gap+nthreads_per_block-1)/nthreads_per_block;

    int shared_memory_per_block = 48*1024;
    
    std::array<int,9> host_gap_list{9,12,6,3,16,8,4,2,1};
    auto device_gap_list_uptr = allocate_device_memory2<int>(host_gap_list.size());

    cudaError_t err = cudaMemcpy(device_gap_list_uptr.get(), host_gap_list.data(), host_gap_list.size()*sizeof(int), cudaMemcpyHostToDevice);

    if (err != cudaSuccess) {
      throw bad_cuda_copy();
    }
    
    sort_extracted_subsequence<<<nblocks,
      nthreads_per_block,
      shared_memory_per_block
      >>>(list,
	  size,
	  device_gap_list_uptr.get(),
	  host_gap_list.size(),
	  base_gap);
    
  
    
  }


  
  void OptimizedSorter::sort_internal_GF_GTX_1060_1000(float* list, int size){

    // constexpr int max_shared_memory_per_block =  48*1024;
    constexpr int nthreads_per_block =  256;
    constexpr int base_gap = 27;

    constexpr int nblocks = (base_gap+256-1)/256;
    int shared_memory_per_block = 48*1024;

    std::array<int,14> host_gap_list{32,16,24,8,36,12,4,18,6,2,27,9,3,1};
    auto device_gap_list_uptr = allocate_device_memory2<int>(host_gap_list.size());

    cudaError_t err = cudaMemcpy(device_gap_list_uptr.get(), host_gap_list.data(), host_gap_list.size()*sizeof(int), cudaMemcpyHostToDevice);

    if (err != cudaSuccess) {
      throw bad_cuda_copy();
    }
    
    sort_extracted_subsequence<<<nblocks,
      nthreads_per_block,
      shared_memory_per_block>>>(list,
				 size,
				 device_gap_list_uptr.get(),
				 host_gap_list.size(),
				 base_gap);
    
  }


  
  void OptimizedSorter::sort_internal(float* device_list, int size){
    if(size == 1000){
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
    
