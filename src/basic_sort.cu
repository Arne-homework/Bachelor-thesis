#include <stdio.h>
#include <vector>
#include <cuda_runtime.h>
#include <exception>


#include "prattsort/basic_sort.hpp"
//#include "private/basic_sort.hpp"

// from the cuda tutorial
#define MAX_THREADS_PER_BLOCK 1024 

namespace prattsort{

  /** @brief a basic generator for pass gaps.
   *
   *  This generator considers the gaps in a field, going up goes to the next three times greater gap,
   *     going right goes to a 2 times greater gap.
   *  This generator traverses the gapspace rowwise.
   * 
   */
  class RowwisePassGenerator{
  private:
    std::size_t list_size_=0;
    std::size_t next_pass_=0;

  public:
    explicit RowwisePassGenerator(std::size_t list_size):list_size_(list_size){
      this->next_pass_ = this->calculate_first_pass(list_size);
    }



    std::size_t next(){
      std::size_t ret_val = this->next_pass_;
      // 0 indicates an exhausted generator.
      if(this->next_pass_== 0){
	throw std::exception();//"PassGenerator is Exhausted";
      }	else if (this->next_pass_ == 1){
	this->next_pass_ = 0;
      } else if (this->next_pass_%2 == 0){
	//if we can go to the left, go to the left.
	this->next_pass_ = this->next_pass_ /2; 
      } else {
	// we can (and have to) go down. 
	this->next_pass_ = this->next_pass_ /3;
	// go to the rightmost value in the next row.
	while(this->next_pass_*2 < this->list_size_){
	  this->next_pass_ = this->next_pass_*2;
	}
      }
      return ret_val;
    }



    bool is_exhausted(){
      return this->next_pass_ == 0;
    }
  private:
    // finds the starting gap value (for the first pass).
    std::size_t calculate_first_pass(std::size_t list_size){
      if (list_size==0){
	return 0;
      }
      std::size_t pass=1;
      //navigate to the topmost row.
      while(pass*3 < list_size){
	pass = pass*3;
      }
      //  go to the rightmost gap in this row. 
      if (pass*2 < list_size){
	pass = pass*2;
      }
      return pass;
    }
  };


  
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
