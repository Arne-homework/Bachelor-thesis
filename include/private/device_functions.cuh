#ifndef PRATTSORT_PRIVATE_DEVICE_FUNCTIONS_CUH
#define PRATTSORT_PRIVATE_DEVICE_FUNCTIONS_CUH

namespace prattsort{
  namespace optsort{

    //// compare and exchange on the device
    /*inline
      void __device__ device_compare_exchange_kernel(float* lower, float* higher){
      if(*lower > *higher ){
      float tmp = *lower ;
      *lower = *higher   ;
      *higher = tmp      ;
      }
      }
    */
  }
  
  namespace internal{

    /** @brief  implements the compare and exchange operation
     *
     * improved version
     */
    inline
    void  __device__ compare_exchange_kernel(float* left, float* right){
      // first load both elements into registers, this avoids unneccessary (usually shared) memory accesses
      float leftr = *left;
      float rightr = *right;
      if(leftr > rightr ){
	*left = rightr      ;
	*right = leftr      ;
      }
    }

  }
}



#endif //PRATTSORT_PRIVATE_DEVICE_FUNCTIONS_CUH
