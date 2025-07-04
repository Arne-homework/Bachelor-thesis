#ifndef PRATTSORT_PRATTSORT_DEVICE_UPTR_HPP
#define PRATTSORT_PRATTSORT_DEVICE_UPTR_HPP


#include <cuda_runtime.h>
#include <memory>

#include "prattsort/exception.hpp"


namespace prattsort{
  namespace internal{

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
    device_uptr_t<value_t> allocate_device_memory(int n_elements){
      value_t *device_memory = NULL;
      cudaError_t err = cudaMalloc((void **)&device_memory
				   , n_elements*sizeof(value_t));
      
      if (err != cudaSuccess) {
	throw bad_device_alloc();
      }
      return device_uptr_t<value_t>(device_memory);
    }
  }
}

#endif // PRATTSORT_PRATTSORT_DEVICE_UPTR_HPP
