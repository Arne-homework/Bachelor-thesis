
#include "prattsort/stream_aware_sorter_implementation.hpp"

namespace prattsort{
  namespace optsort{
    namespace stream_aware{
      namespace on_device{

	/** @brief  implements the compare and exchange operation
	 *
	 *
	 */
	void __device__ compare_exchange_kernel(float* left, float* right){
	  // first load both elements into registers, this avoids unneccessary (usually shared) memory accesses
	  float leftr = *left;
	  float rightr = *right;
	  if(leftr > rightr ){
	    *left = rightr      ;
	    *right = leftr      ;
	  }
	}

	


	/** @brief calculates the maximum possible number of elements in a chain.
	 *
	 */
	int __host__ __device__ max_number_of_elements_in_chain(int list_size, int base_gap){
	  return (list_size + base_gap -1)/base_gap;
	}


	/** @brief contains all necessary functions for to implement an extracted chain sorting in simple configuration
	 *
	 */
	namespace extracted_chain_simple_config{

	  /** @brief implements a simple pass
	   *
	   * uses a simple configuration with simple compare exchange kernels 
	   */
	  void __device__ pass_simple_configuration(float* list,
						    int gap,
						    int nelements_in_list){
	    for(int ice = 0; ice < nelements_in_list-gap; ice++ ){
	      on_device::compare_exchange_kernel(list+ice, list+ice+gap);
	    }
	  }

	  /** @brief calculates the buffer size per thread
	   *
	   */
	  int __host__ __device__ buffer_size_per_thread(int nmax_elements_in_chain){
	    return (((nmax_elements_in_chain +32-1)/32)*32+1);
	  }




	  //// sort an extracted subsequence
	  void __global__ sort(float* list,
			       int list_size,
			       int*gaps,
			       int ngaps,
			       int base_gap){
      
	    int threadid = threadIdx.x + blockDim.x*blockIdx.x; // the id of the current thread in the microtile 
	    int in_block_id =threadIdx.x;
	    // we use shared memory as a manually managed buffers
	    // this 
	    extern __shared__ float buffers[];
	    if(threadid < base_gap){
	      int nmax_elements_in_chain = max_number_of_elements_in_chain(list_size,base_gap); // maximum number of elements any thread can have in the sequence
	      // each thread has a dedicated buffer in the full buffers argument.
	      // the start of each area is at a multiple of 33 (number of banks+1)
	      // to avoid bank conflicts
	      int buffer_start_idx  = buffer_size_per_thread(nmax_elements_in_chain)*in_block_id;
	      float * buffer = buffers+buffer_start_idx;
	      int nelements_in_chain = 0;
	      //load the elements into buffer
	      for (int i =0 ; i< nmax_elements_in_chain; i++){
		int src = i*base_gap+threadid;
		if(src <  list_size){
		  nelements_in_chain ++;
		  float tmp = list[src];
		  buffer[i] = tmp; // copy element from device_memory into shared_memory	  
		}
	      }

	      for (int i=0; i < ngaps; i++){
		pass_simple_configuration(buffer,
					  gaps[i],
					  nelements_in_chain);
	      } 
      
	      for (int i =0 ; i< nmax_elements_in_chain; i++){
		int dst = i*base_gap+threadid;
		if(dst <  list_size){
		  list[dst] = buffer[i]; // copy element from shared memory intoglobal memory	  
		}
	      }
	    }
	  }
	}
      }
	
      
      void sort_extracted_chain_simple_config(cudaStream_t stream,
					      float * list_start,
					      int list_size,
					      int base_gap,
					      int* relative_gaps,
					      const int* relative_gaps_host,
					      int nrelative_gaps,
					      int nthreads_per_block,
					      int nblocks
					      ){

	// calculate the amount of shared memory needed.
	int shared_memory = on_device::extracted_chain_simple_config::buffer_size_per_thread(on_device::max_number_of_elements_in_chain(list_size,base_gap))*nthreads_per_block*sizeof(float);
	
	on_device::extracted_chain_simple_config::sort<<<
	  nblocks,
	    nthreads_per_block,
	    shared_memory,
	    stream
	    >>>(list_start,
		list_size,
	        relative_gaps,
		nrelative_gaps,
		base_gap);

       
      }
	
      


      

    }
  }
}
