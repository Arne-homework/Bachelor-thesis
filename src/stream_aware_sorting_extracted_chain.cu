#include <cooperative_groups.h>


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
	  template<int nthreads_per_chain=1>
	  int __host__ __device__ buffer_size_per_chain(int nmax_elements_in_chain){
	    return (((nmax_elements_in_chain +32-1-nthreads_per_chain)/32)*32+nthreads_per_chain);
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
		int buffer_start_idx  = buffer_size_per_chain(nmax_elements_in_chain)*in_block_id;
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



	    /** @brief sort an extracted subsequence with galloping kernels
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
		int buffer_start_idx  = buffer_size_per_chain(nmax_elements_in_chain)*in_block_id;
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


	  namespace tiled_block_with_galloping_kernel{
	    namespace cg = cooperative_groups;

	    template <int thread_block_tile_size>
	    using thread_tile_T = cg::template thread_block_tile<thread_block_tile_size , cg::thread_block> ;

	    
	    /** @brief implements a simple pass
	     *
	     * uses a galloping kernels 
	     */
	    template<int nthreads_per_chain>
	    void __device__ pass_galloping_kernels(thread_tile_T<nthreads_per_chain> thread_tile,
						   float* list,
						   int gap,
						   int nelements_in_list){

	      // we need to handle <gap> subchains with num_threads threads. 
	      // 
	      for (int ichain_tile=0; ichain_tile*thread_tile.num_threads() < gap  ;++ichain_tile ){
		const int ichain = ichain_tile*thread_tile.num_threads() + thread_tile.thread_rank();

		// if the chain index is smaller than the gap (e.g. think of a gap of 1 and 4 threads in a tile...)
		// and there are at least 2 elements in this subchain
		if ( (ichain<gap)and (ichain+gap<nelements_in_list) ){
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
	    template <int nthreads_per_chain>
	    void __global__ sort(float* list,
				 int list_size,
				 int*gaps,
				 int ngaps,
				 int base_gap){
	      using thread_tile_t = thread_tile_T<nthreads_per_chain>;
	      //int threadid = threadIdx.x + blockDim.x*blockIdx.x; // the id of the current thread in the microtile 
	      // we use shared memory as a manually managed buffers
	      // this 
	      extern __shared__ float buffers[];
	      cg::thread_block block_group = cg::this_thread_block();
	      thread_tile_t thread_tile = cg::tiled_partition<nthreads_per_chain, cg::thread_block>(block_group);

	      // determine which b_g-chain this thread_tile works on.
	      const int  chainid = (blockDim.x/nthreads_per_chain)*blockIdx.x
		+ thread_tile.meta_group_rank();
	      
	      if(chainid < base_gap){
		int nmax_elements_in_chain = max_number_of_elements_in_chain(list_size,base_gap); // maximum number of elements any thread can have in the sequence
		// each thread has a dedicated buffer in the full buffers argument.
		// the start of each area is at a multiple of 33 (number of banks+1)
		// to avoid bank conflicts
		int buffer_start_idx  = buffer_size_per_chain<nthreads_per_chain>(nmax_elements_in_chain)*thread_tile.meta_group_rank();
		float * buffer = buffers+buffer_start_idx;

		// only the first thread in a tile loads the memory.
		// because as each group handles its own chain, the chain has only to be loaded once per thread_tile
		//
		int nelements_in_chain;
		if(thread_tile.thread_rank()==0){
		  nelements_in_chain = copy_from_device_memory_to_shared_memory(list,list_size,chainid,base_gap,buffer);
		}
		// broadcast the number of loaded elements to all threads in this tile.
		nelements_in_chain = thread_tile.shfl(nelements_in_chain, 0);
		
		for (int i=ngaps-1; i >=0 ; --i){
		  pass_galloping_kernels<nthreads_per_chain>(thread_tile,
								 buffer,
								 gaps[i],
								 nelements_in_chain);
		} 
		if(thread_tile.thread_rank()==0){
		  copy_from_shared_memory_to_device_memory(list,list_size,chainid,base_gap,buffer);
		}
	      }
	    }

	  }


	  namespace tiled_block{
	    namespace cg = cooperative_groups;

	    

	    template <int nthreads_per_chain>
	    using thread_tile_T = cg::template thread_block_tile<nthreads_per_chain , cg::thread_block> ;

	    template<class thread_tile_t>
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


	    
	    /** @brief implements a simple pass
	     *
	     * uses a simple configuration with  compare exchange kernels
	     *  and a block partitioned into 
	     */
	    template<int nthreads_per_chain>
	    void __device__ pass_simple(thread_tile_T<nthreads_per_chain> thread_tile,
					float* list,
					int gap,
					int nelements_in_list){

	      // we need to handle <gap> subchains with num_threads threads. 
	      //
	      int ice_tile_start=0;
	      int num_threads = thread_tile.num_threads();
	      for (; ice_tile_start < nelements_in_list-gap-num_threads+1  ;
		   ice_tile_start+= thread_tile.num_threads() ){
		int ileft = ice_tile_start + thread_tile.thread_rank();
		int iright = ileft + gap;
		
	        lockstep_compare_exchange_kernel(thread_tile,list+ileft,list+iright);
	      }
	      if(thread_tile.thread_rank()==0){
		for(int ice = ice_tile_start; ice<nelements_in_list-gap ;++ice){
		  on_device::compare_exchange_kernel(list+ice,list+ice+gap);
		}
	      }
	    }
	    


	    /** @brief sort an extracted subsequence (in simple configuration)
	     *
	     */
	    template <int nthreads_per_chain>
	    void __global__ sort(float* list,
				 int list_size,
				 int*gaps,
				 int ngaps,
				 int base_gap){
	      using thread_tile_t = thread_tile_T<nthreads_per_chain>;
	      //int threadid = threadIdx.x + blockDim.x*blockIdx.x; // the id of the current thread in the microtile 
	      // we use shared memory as a manually managed buffers
	      // this 
	      extern __shared__ float buffers[];
	      cg::thread_block block_group = cg::this_thread_block();
	      thread_tile_t thread_tile = cg::tiled_partition<nthreads_per_chain, cg::thread_block>(block_group);
	      const int thread_rank = thread_tile.thread_rank();
	      const int num_threads = thread_tile.num_threads();
	      // determine which b_g-chain this thread_tile works on.
	      const int  chainid = (blockDim.x/nthreads_per_chain)*blockIdx.x
		+ thread_tile.meta_group_rank();
	      
	      if(chainid < base_gap){
		int nmax_elements_in_chain = max_number_of_elements_in_chain(list_size,base_gap); // maximum number of elements any thread can have in the sequence
		// each thread has a dedicated buffer in the full buffers argument.
		// the start of each area is at a multiple of 33 (number of banks+1)
		// to avoid bank conflicts
		int buffer_start_idx  = buffer_size_per_chain<nthreads_per_chain>(nmax_elements_in_chain)*thread_tile.meta_group_rank();
		float * buffer = buffers+buffer_start_idx;

		// only the first thread in a tile loads the memory.
		// because as each group handles its own chain, the chain has only to be loaded once per thread_tile
		//
		int nelements_in_chain;
		if(thread_tile.thread_rank()==0){
		  nelements_in_chain = copy_from_device_memory_to_shared_memory(list,list_size,chainid,base_gap,buffer);
		}
		// broadcast the number of loaded elements to all threads in this tile.
		nelements_in_chain = thread_tile.shfl(nelements_in_chain, 0);
		
		for (int i=ngaps-1; i >=0 ; --i){
		  pass_simple<nthreads_per_chain>(thread_tile,
						  buffer,
						  gaps[i],
						  nelements_in_chain);
		}
		if(thread_tile.thread_rank()==0){
		  copy_from_shared_memory_to_device_memory(list,list_size,chainid,base_gap,buffer);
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
	int shared_memory = on_device::extracted_chain::
	  buffer_size_per_chain(on_device::max_number_of_elements_in_chain(list_size,base_gap))*nthreads_per_block*sizeof(float);
	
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
	// its the same as for simple configuration
	int shared_memory = on_device::extracted_chain::buffer_size_per_chain(on_device::max_number_of_elements_in_chain(list_size,base_gap))*nthreads_per_block*sizeof(float);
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


      void sort_extracted_chain_tiled_block_with_galloping_kernel(
								  cudaStream_t stream,
								  float * list_start,
								  int list_size,
								  int base_gap,
								  int* relative_gaps,
								  const int* relative_gaps_host,
								  int nrelative_gaps,
								  int nchains_per_block,
								  int nthreads_per_chain,
								  int nblocks
								  ){

	// calculate the amount of shared memory needed.
	// its the same as for simple configuration
	int nelements_per_chain = on_device::max_number_of_elements_in_chain(list_size,base_gap);
	int shared_memory;
        switch(nthreads_per_chain) {
	case 1:
	shared_memory = on_device::extracted_chain::buffer_size_per_chain<1>(nelements_per_chain)*nchains_per_block*sizeof(float);
	  on_device::extracted_chain::tiled_block_with_galloping_kernel::sort<1><<<
	    nblocks,
	      nchains_per_block*nthreads_per_chain,
	      shared_memory,
	      stream
	      >>>(list_start,
		  list_size,
		  relative_gaps,
		  nrelative_gaps,
		  base_gap);
	  break;
	case 2:
	shared_memory = on_device::extracted_chain::buffer_size_per_chain<2>(nelements_per_chain)*nchains_per_block*sizeof(float);
	  on_device::
	    extracted_chain::
	    tiled_block_with_galloping_kernel::
	    sort<2>
	    <<<
	      nblocks,
		nchains_per_block*nthreads_per_chain,
		shared_memory,
		stream
		>>>(list_start,
		    list_size,
		    relative_gaps,
		    nrelative_gaps,
		    base_gap);
	  break;
	case 4:
	shared_memory = on_device::extracted_chain::buffer_size_per_chain<4>(nelements_per_chain)*nchains_per_block*sizeof(float);
	  on_device::extracted_chain::tiled_block_with_galloping_kernel::sort<4><<<
	    nblocks,
	      nchains_per_block*nthreads_per_chain,
	      shared_memory,
	      stream
	      >>>(list_start,
		  list_size,
		  relative_gaps,
		  nrelative_gaps,
		  base_gap);
	  break;
	case 8:
	shared_memory = on_device::extracted_chain::buffer_size_per_chain<8>(nelements_per_chain)*nchains_per_block*sizeof(float);
	  on_device::extracted_chain::tiled_block_with_galloping_kernel::sort<8><<<
	    nblocks,
	      nchains_per_block*nthreads_per_chain,
	      shared_memory,
	      stream
	      >>>(list_start,
		  list_size,
		  relative_gaps,
		  nrelative_gaps,
		  base_gap);
	  break;
	case 16:
	shared_memory = on_device::extracted_chain::buffer_size_per_chain<16>(nelements_per_chain)*nchains_per_block*sizeof(float);
	  on_device::extracted_chain::tiled_block_with_galloping_kernel::sort<16><<<
	    nblocks,
	      nchains_per_block*nthreads_per_chain,
	      shared_memory,
	      stream
	      >>>(list_start,
		  list_size,
		  relative_gaps,
		  nrelative_gaps,
		  base_gap);
	  break;
	case 32:
	shared_memory = on_device::extracted_chain::buffer_size_per_chain<32>(nelements_per_chain)*nchains_per_block*sizeof(float);
	  on_device::extracted_chain::tiled_block_with_galloping_kernel::sort<32><<<
	    nblocks,
	      nchains_per_block*nthreads_per_chain,
	      shared_memory,
	      stream
	      >>>(list_start,
		  list_size,
		  relative_gaps,
		  nrelative_gaps,
		  base_gap);
	  break;
	default:
	  throw std::exception(); // called with an illegal number or chains_per block.
	}
      }
      

      void sort_extracted_chain_tiled_block(
					    cudaStream_t stream,
					    float * list_start,
					    int list_size,
					    int base_gap,
					    int* relative_gaps,
					    const int* relative_gaps_host,
					    int nrelative_gaps,
					    int nchains_per_block,
					    int nthreads_per_chain,
					    int nblocks
					    ){

	// calculate the amount of shared memory needed.
	// its the same as for simple configuration
	int nelements_per_chain = on_device::max_number_of_elements_in_chain(list_size,base_gap);
	int shared_memory;
        switch(nthreads_per_chain) {
	case 1:
	shared_memory = on_device::extracted_chain::buffer_size_per_chain<1>(nelements_per_chain)*nchains_per_block*sizeof(float);
	  on_device::extracted_chain::tiled_block::sort<1><<<
	    nblocks,
	      nchains_per_block*nthreads_per_chain,
	      shared_memory,
	      stream
	      >>>(list_start,
		  list_size,
		  relative_gaps,
		  nrelative_gaps,
		  base_gap);
	  break;
	case 2:
	shared_memory = on_device::extracted_chain::buffer_size_per_chain<2>(nelements_per_chain)*nchains_per_block*sizeof(float);
	  on_device::
	    extracted_chain::
	    tiled_block::
	    sort<2>
	    <<<
	      nblocks,
		nchains_per_block*nthreads_per_chain,
		shared_memory,
		stream
		>>>(list_start,
		    list_size,
		    relative_gaps,
		    nrelative_gaps,
		    base_gap);
	  break;
	case 4:
	shared_memory = on_device::extracted_chain::buffer_size_per_chain<4>(nelements_per_chain)*nchains_per_block*sizeof(float);
	  on_device::extracted_chain::tiled_block::sort<4><<<
	    nblocks,
	      nchains_per_block*nthreads_per_chain,
	      shared_memory,
	      stream
	      >>>(list_start,
		  list_size,
		  relative_gaps,
		  nrelative_gaps,
		  base_gap);
	  break;
	case 8:
	shared_memory = on_device::extracted_chain::buffer_size_per_chain<8>(nelements_per_chain)*nchains_per_block*sizeof(float);
	  on_device::extracted_chain::tiled_block::sort<8><<<
	    nblocks,
	      nchains_per_block*nthreads_per_chain,
	      shared_memory,
	      stream
	      >>>(list_start,
		  list_size,
		  relative_gaps,
		  nrelative_gaps,
		  base_gap);
	  break;
	case 16:
	shared_memory = on_device::extracted_chain::buffer_size_per_chain<16>(nelements_per_chain)*nchains_per_block*sizeof(float);
	  on_device::extracted_chain::tiled_block::sort<16><<<
	    nblocks,
	      nchains_per_block*nthreads_per_chain,
	      shared_memory,
	      stream
	      >>>(list_start,
		  list_size,
		  relative_gaps,
		  nrelative_gaps,
		  base_gap);
	  break;
	case 32:
	shared_memory = on_device::extracted_chain::buffer_size_per_chain<32>(nelements_per_chain)*nchains_per_block*sizeof(float);
	  on_device::extracted_chain::tiled_block::sort<32><<<
	    nblocks,
	      nchains_per_block*nthreads_per_chain,
	      shared_memory,
	      stream
	      >>>(list_start,
		  list_size,
		  relative_gaps,
		  nrelative_gaps,
		  base_gap);
	  break;
	default:
	  throw std::exception();
	}
      }

    }
  }
}
