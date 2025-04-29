#include <stdio.h>
#include <vector>
#include <cuda_runtime.h>
#include <exception>

#include "basic_sort.hpp"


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
    RowwisePassGenerator(std::size_t list_size):list_size_(list_size){
      this->next_pass_ = this->calculate_first_pass(list_size);
    }



    std::size_t next(){
      std::size_t ret_val = this->next_pass_;
      // 0 indicates an exhausted generator.
      if(this->next_pass_==0){
	throw std::exception();//"PassGenerator is Exhausted";
      }	else if (this->next_pass_ ==1){
	this->next_pass_ = 0;
      } else if (this->next_pass_%2 ==0){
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


  void basic_sort(std::vector<float>& host_list ){

    cudaError_t err = cudaSuccess;
    
    float* device_list = allocate_device_memory(host_list.size(), "allocating device memory failed because: ", "\n");

    
    
    

    err = cudaFree(device_list);
    
    if (err != cudaSuccess){
      fprintf(stderr, "Failed to free device vector  (error code %s)!\n",
	      cudaGetErrorString(err));
      exit(EXIT_FAILURE); 
    }

  }
}
