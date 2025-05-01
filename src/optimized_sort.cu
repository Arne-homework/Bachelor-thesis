#include <stdio.h>
#include <vector>
#include <cuda_runtime.h>
#include <memory>


#include "prattsort/optimized_sort.hpp"
#include "prattsort/exception.hpp"


namespace prattsort{

  struct DeviceMemoryFreer{
    void operator()(float* ptr) {
      cudaError_t err = cudaFree(ptr);
      if (err!= cudaSuccess){
	throw bad_device_dealloc();
      }
    }
    
  };

  
  // using a custom unique pointer to automatically free 
  using device_uptr_t =  std::unique_ptr<float, DeviceMemoryFreer>;


  
  device_uptr_t allocate_device_memory2(int memory_size){
    float *device_memory = NULL;
    cudaError_t err = cudaMalloc((void **)&device_memory
				 , memory_size);
    
    if (err != cudaSuccess) {
      throw bad_device_alloc();
    }
    return device_uptr_t(device_memory);
  };
  


  void OptimizedSorter::sort(std::vector<float>& host_list){
    allocate_device_memory2(host_list.size()*sizeof(float));    
  }
}
    
