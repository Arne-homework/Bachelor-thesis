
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


	/** @brief implements a galloping kernel.
	 *
	 */
	void __device__ compare_exchange_kernel_galloping_to_right(float& value,
								   float* left,
								   float* right ){
	  // before 
	  float rightr = *right;
	  if (value > rightr) {
	    *left =rightr;
	  }else {
	    *left = value;
	    value = rightr;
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
	namespace extracted_chain {

	  /** @brief calculates the buffer size per thread
	   *
	   */
	  int __host__ __device__ buffer_size_per_thread(int nmax_elements_in_chain){
	    return (((nmax_elements_in_chain +32-1)/32)*32+1);
	  }



	  int __device__ copy_from_device_memory_to_shared_memory(float * list,
								  int list_size,
								  int chain_start,
								  int base_gap,
								  float * buffer
								  ){
	    int nelements_in_chain = 0;
	    for(int ielement=chain_start; ielement<list_size  ; ielement += base_gap){
	      buffer[nelements_in_chain] = list[ielement]; 
	      ++nelements_in_chain;
	    }
	    return nelements_in_chain;
	    
	  }


	  
	  void __device__ copy_from_shared_memory_to_device_memory(float * list,
								   int list_size,
								   int chain_start,
								   int base_gap,
								   float * buffer
								   ){
	    int nelements_in_chain = 0;
	    for(int ielement=chain_start; ielement<list_size  ; ielement += base_gap){
	      list[ielement]=buffer[nelements_in_chain] ; 
	      ++nelements_in_chain;
	    }
	    
	  }

	  

	  namespace simple_config{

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


	  
	    /** @brief sort an extracted subsequence (in simple configuration)
	     *
	     */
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
		int nelements_in_chain = copy_from_device_memory_to_shared_memory(list,list_size,threadid,base_gap,buffer);

		for (int i=ngaps-1; i >=0 ; --i){
		  pass_simple_configuration(buffer,
					    gaps[i],
					    nelements_in_chain);
		} 
		copy_from_shared_memory_to_device_memory(list,list_size,threadid,base_gap,buffer);
	      }
	    }
	  }


	  namespace galloping_kernel{

	    /** @brief implements a simple pass
	     *
	     * uses a simple configuration with simple compare exchange kernels 
	     */
	    void __device__ pass_galloping_kernels(float* list,
						   int gap,
						   int nelements_in_list){
	      
	      for (int ichain=0; ichain<gap; ++ichain){
		if (ichain+gap < nelements_in_list){
		  float*left = list+ichain;
		  float value = *left;
		  float *right = left;
		  for(int iright = ichain+gap; iright<nelements_in_list; iright+=gap){
		    left = right;
		    right = right+gap;
		    compare_exchange_kernel_galloping_to_right(value,left,right);		    
		  }
		  *right=value;
		}
	      }
	    }



	    /** @brief sort an extracted subsequence (in simple configuration)
	     *
	     */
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
		int nelements_in_chain = copy_from_device_memory_to_shared_memory(list,list_size,threadid,base_gap,buffer);

		for (int i=ngaps-1; i >=0 ; --i){
		  pass_galloping_kernels(buffer,
					 gaps[i],
					 nelements_in_chain);
		} 
		copy_from_shared_memory_to_device_memory(list,list_size,threadid,base_gap,buffer);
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
	int shared_memory = on_device::
	  extracted_chain::
	  buffer_size_per_thread(
				 on_device::max_number_of_elements_in_chain(list_size,base_gap))*nthreads_per_block*sizeof(float);
	
	on_device::extracted_chain::simple_config::sort<<<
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
	

      
      void sort_extracted_chain_galloping_kernel(cudaStream_t stream,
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
	// its the same as for shared memory
	int shared_memory = on_device::extracted_chain::buffer_size_per_thread(on_device::max_number_of_elements_in_chain(list_size,base_gap))*nthreads_per_block*sizeof(float);
	on_device::extracted_chain::galloping_kernel::sort<<<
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
