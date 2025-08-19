#ifndef PRATTSORT_PRIVATE_DEVICE_FUNCTIONS_CUH
#define PRATTSORT_PRIVATE_DEVICE_FUNCTIONS_CUH

namespace prattsort{

  namespace internal{
      /* We use, what I call a rotating buffer.
       *  We pretend to have infinte elements but only buffer_size consecutive elements can be used at any time.
       * this could be mapped to a finite buffer by i_actual = i% buffer_size
       *
       * however as we find each new index from another index and an offset (smaller than buffer_size) we can replace the modulo operation with a ternary.
       */



      /** @brief subtracts some amount from an index into the rotatingbuffer
       *
       * the subtrahend must be smaller than buffer_size
       */
     inline
      __device__ int sub_from_index(
	  const int index,       // the index
	  const int sub,         // subtrahend, must be smaller than buffer_size
	  const int buffer_size  // the size of the buffer
      ){
	const int i = index-sub;
	return i<0? i+buffer_size: i;
      }



      /** @brief adds some amount to an index into the rotating buffer.
       *
       * the summand must be smaller (or equal) to the buffer size.
       */
     inline
      __device__ int add_to_index(
	  const int index,
	  const int add,
	  const int buffer_size
      ){
	const int i = index+add;
	return i>=buffer_size? i-buffer_size: i;
      }



      /** @brief calculate size of a buffer for a single chain.
       *
       */
      template<int nthreads_per_chain=1>
      inline
      __device__ __host__ float calculate_buffer_size_per_chain(const int plow_footprint){
	// for the simple case the buffer size is the plow_footprint
	// "rounded" to the next larger multiple of 32 +1 to avoid bank conflicts
	return ((plow_footprint -nthreads_per_chain+32-1)/32)*32+nthreads_per_chain;
      }

    /** @brief uses a galloping kernel
     *
     *
     * on input expects value to contain the value that should be in *right (but possibly not yet )
     */
    inline __device__    void galloping_kernel_to_left(
	float& value,
	float* const left,
	float* const right
    ){
      float leftr = *left;
      if (leftr > value){
	*right = leftr;
      } else{
	*right = value;
	value=leftr;
      }
    }



    /** @brief  implements the compare and exchange operation
     *
     * improved version
     */
    inline
     __device__ void  compare_exchange_kernel(float* left, float* right){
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
      // generally a thread_tile should be a subset of a warp, so the sync becomes a noop.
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
