#include <stdio.h>
#include <vector>
#include <cuda_runtime.h>
#include <exception>


#include "prattsort/basic_sort.hpp"
//#include "private/basic_sort.hpp"

// from the cuda tutorial
#define MAX_THREADS_PER_BLOCK 1024 

namespace prattsort{



  
  static float* allocate_device_memory(const size_t size, const char* on_fail1, const char* on_fail2){
    float *d_f = NULL;
    cudaError_t err = cudaMalloc((void **)&d_f, size);
    
    if (err != cudaSuccess) {
      fprintf(stderr, "%s%s%s",
	      on_fail1,
	      cudaGetErrorString(err),
	      on_fail2);
      exit(EXIT_FAILURE);
    }
    return d_f;
    
  }



  __global__ void passKernel(float* device_list, int gap, int size){
    int left = blockDim.x * blockIdx.x + threadIdx.x;
    int right = left +gap;
    if (right < size) {
      if (device_list[left]>device_list[right] ){
	float tmp = device_list[left];
	device_list[left] = device_list[right];
	device_list[right] = tmp;
      }
    }

  }
  


  void basic_sort_pass(float* device_list, std::size_t size, std::size_t gap){

    // semi-arbitrarily choosen
    //  must be smaller or equal to the cuda limit of 1024
    const int max_block_size = 256;
    
    const std::size_t nces = size-gap ;// number of CEs needed

    const std::size_t block_size = max_block_size;

    const std::size_t nblocks = (nces + block_size -1)/block_size;

    passKernel<<<nblocks, block_size>>>(device_list, static_cast<int>(gap), static_cast<int>(size)); 

    

  }
  

  
  void basic_sort(std::vector<float>& host_list ){

    cudaError_t err = cudaSuccess;
    
    float* device_list = allocate_device_memory(host_list.size()*sizeof(float), "allocating device memory failed because: ", "\n");

    
    err = cudaMemcpy(device_list, host_list.data(), host_list.size()*sizeof(float), cudaMemcpyHostToDevice);

    if (err != cudaSuccess) {
      fprintf(stderr,
	      "Failed to copy vector from host to device (error code %s)!\n",
	      cudaGetErrorString(err));
      exit(EXIT_FAILURE);
    }


    RowwisePassGenerator generator(host_list.size());

    while(!generator.is_exhausted()){
      basic_sort_pass(device_list, host_list.size(), generator.next());
    }

    err = cudaMemcpy(host_list.data(), device_list, host_list.size() *sizeof(float), cudaMemcpyDeviceToHost);

    if (err != cudaSuccess) {
      fprintf(stderr,
	      "Failed to copy vector from device to host (error code %s)!\n",
	      cudaGetErrorString(err));
      exit(EXIT_FAILURE);
    }

    
    err = cudaFree(device_list);
    
    if (err != cudaSuccess){
      fprintf(stderr, "Failed to free device vector  (error code %s)!\n",
	      cudaGetErrorString(err));
      exit(EXIT_FAILURE); 
    }

  }
}
