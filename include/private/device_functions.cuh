#ifndef PRATTSORT_PRIVATE_DEVICE_FUNCTIONS_CUH
#define PRATTSORT_PRIVATE_DEVICE_FUNCTIONS_CUH

namespace prattsort{
  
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


    /** @brief a compare and exchange kernel that works in lockstep over thread tile. 
     *
     */
    template<class thread_tile_t>
    inline
    void __device__ lockstep_compare_exchange_kernel(thread_tile_t thread_tile,
						     float* left,
						     float*right){
      float leftr = *left;
      thread_tile.sync();
      float rightr = *right;
      thread_tile.sync();
      if(leftr > rightr ){
	*left = rightr      ;
      }
      thread_tile.sync();
      if(leftr > rightr ){
	*right = leftr      ;
      }
      thread_tile.sync();
    }

  }
}



#endif //PRATTSORT_PRIVATE_DEVICE_FUNCTIONS_CUH
