#include <cooperative_groups.h>


#include "prattsort/stream_aware_sorter_implementation.hpp"
#include "private/device_functions.cuh"

namespace prattsort{
  namespace internal{
    namespace {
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
      __device__ __host__ float calculate_buffer_size_per_chain(const int plow_footprint){
	// for the simple case the buffer size is the plow_footprint
	// "rounded" to the next larger multiple of 32 +1 to avoid bank conflicts 
	return ((plow_footprint -nthreads_per_chain+32-1)/32)*32+nthreads_per_chain;
      }


      namespace simple_configuration{
	namespace cg = cooperative_groups;




	


      }

    }

    namespace simple_configuration{
      namespace {
	namespace cg = cooperative_groups;



	template <int thread_block_tile_size>
	using thread_tile_T = cg::template thread_block_tile<thread_block_tile_size , cg::thread_block> ;
	


	/** @brief load a single element from the list into the buffer 
	 *
	 * loads an element and updates list_next_load and ibuffer_next_load
	 */
	__device__ void load_element(
	    float *& list_next_load,
	    const int base_gap,
	    float  * const   buffer,
	    int& ibuffer_next_load,
	    const int  buffer_size
	){
	  *(buffer + ibuffer_next_load) = *list_next_load;
	  list_next_load  = list_next_load+base_gap;
	  ibuffer_next_load = add_to_index(ibuffer_next_load,1, buffer_size);
	}



	/** @brief load a single element from the list intothe buffer 
	 *
	 * loads an element and updates list_next_load and ibuffer_next_load
	 */
	template<int nthreads_per_chain>
	__device__ void lockstep_load_element(
	    thread_tile_T<nthreads_per_chain> thread_tile,
	    float *& list_next_load,
	    const int base_gap,
	    float * const  buffer,
	    int& ibuffer_next_load,
	    int  buffer_size
	){
	  *(buffer + ibuffer_next_load) = *list_next_load;
	  list_next_load  = list_next_load+base_gap*thread_tile.num_threads();
	  ibuffer_next_load = add_to_index(ibuffer_next_load,thread_tile.num_threads(), buffer_size);
	  thread_tile.sync();
	}



	/** @brief store a single element to the list into the buffer.
	 *
	 * stores an element and updates 
	 */
	void __device__ store_element(
	    float *& list_next_unload,
	    const int base_gap,
	    const float * const  buffer,
	    int& ibuffer_next_unload,
	    const int buffer_size
	){
	  *list_next_unload = *(buffer + ibuffer_next_unload) ;
	  list_next_unload  = list_next_unload+base_gap;
	  ibuffer_next_unload = add_to_index(ibuffer_next_unload,1, buffer_size);
	}



	/** @brief store a single element to the list into the buffer.
	 *
	 * stores an element and updates 
	 */
	template<int nthreads_per_chain>
	void __device__ lockstep_store_element(
	    thread_tile_T<nthreads_per_chain> thread_tile,
	    float *& list_next_unload,
	    int base_gap,
	    float *  buffer,
	    int& ibuffer_next_unload,
	    int buffer_size
	){
	  *list_next_unload = *(buffer + ibuffer_next_unload) ;
	  list_next_unload  = list_next_unload+base_gap*thread_tile.num_threads();
	  ibuffer_next_unload = add_to_index(ibuffer_next_unload,thread_tile.num_threads(), buffer_size);
	  thread_tile.sync();
	}



	/** @brief  execute the gaps in a plow.
	 *
	 * can also be used for a partial plow.
	 */
	void __device__ execute_plow(
	    float * const buffer,
	    const int ilast_offset, // one after the upper offset of the first  gap to be executed
	    const int buffer_size,
	    const int * const gaps,
	    const int ngaps
	){
	      
	  int upper_offset = sub_from_index(ilast_offset,1,buffer_size) ;
	  for(int igap=ngaps-1; igap >=0; --igap){
	    const int lower_offset = sub_from_index(upper_offset,gaps[igap],buffer_size);
	    compare_exchange_kernel(buffer+lower_offset, buffer+upper_offset);
	    upper_offset = lower_offset;
	  }
	}



	/** @brief  execute the gaps in a plow.
	 *
	 * can also be used for a partial plow.
	 */
	template<int nthreads_per_chain>
	void __device__ lockstep_execute_plow(
	    thread_tile_T<nthreads_per_chain> thread_tile,
	    float * const buffer,
	    const int ilast_offset, // one after the upper offset of the first  gap to be executed
	    const int buffer_size,
	    const int * const gaps,
	    const int ngaps
	){
	      
	  int upper_offset = sub_from_index(ilast_offset,thread_tile.num_threads(),buffer_size) ;
	  for(int igap=ngaps-1; igap >=0; --igap){
	    const int lower_offset = sub_from_index(upper_offset,gaps[igap],buffer_size);
	    lockstep_compare_exchange_kernel(thread_tile,buffer+lower_offset, buffer+upper_offset);
	    upper_offset = lower_offset;
	  }
	}



	/** @brief copies gaps from device memory to a buffer (in shared_memory)
	 *
	 */
	void __device__ copy_gaps(
	    const int * const gaps_list,
	    const int ngaps,
	    int * const gaps_buffer
	){
	  for (int igap=0; igap<ngaps; igap++){
	    *(gaps_buffer+igap) = *(gaps_list+igap);
	  }
	}



	/** @brief calculates the size of the plow in the shared buffer.
	 *
	 * 
	 */
	template<int nthreads_per_chain=1>
	__device__ __host__ int calculate_plow_footprint(
	    const int* const  gaps,
	    const int ngaps
	){
	  //for this configuration the plow footprint is simply the sum of gaps plus the number of threads per chain.  
	  int footprint = nthreads_per_chain;
	  for (int igap=0; igap < ngaps; ++igap){
	    footprint += gaps[igap];
	  }
	  return footprint;
	}

   

	/** @brief advance the plow a single element
	 *
	 */
	void __device__ advance_plow(
	    float *& list_next_load,
	    float *& list_next_unload,
	    const int base_gap,
	    const int  * const gaps, // we assume that gaps are ordered first to base_gap
	    const int   ngaps,
	    float * const buffer,
	    int& ibuffer_next_load,
	    int& ibuffer_next_unload,
	    const int buffer_size
	){
	  load_element(list_next_load, base_gap, buffer, ibuffer_next_load, buffer_size);
	  execute_plow(buffer, ibuffer_next_load,buffer_size, gaps, ngaps);
	  store_element(list_next_unload, base_gap, buffer, ibuffer_next_unload, buffer_size);
	}



	/** @brief advance the plow a nthreads_per_chain elements syncing 
	 *
	 */
	template<int nthreads_per_chain>
	void __device__ lockstep_advance_plow(
	    thread_tile_T<nthreads_per_chain> thread_tile,
	    float *& list_next_load,
	    float *& list_next_unload,
	    const int base_gap,
	    const int * const gaps, // we assume that gaps are ordered first to base_gap
	    const int   ngaps,
	    float * const buffer,
	    int& ibuffer_next_load,
	    int& ibuffer_next_unload,
	    const int buffer_size
	){
	  lockstep_load_element<nthreads_per_chain>( thread_tile,list_next_load, base_gap, buffer, ibuffer_next_load, buffer_size);
	  lockstep_execute_plow<nthreads_per_chain>(thread_tile, buffer, ibuffer_next_load,buffer_size, gaps, ngaps);
	  lockstep_store_element<nthreads_per_chain>(thread_tile,list_next_unload, base_gap, buffer, ibuffer_next_unload, buffer_size);
	}



	/** @brief wind up of a left blocked macro tile.
	 *
	 */
	void __device__ start_blocked(
	    float*& list_next_load,
	    float*& list_next_unload,
	    const int base_gap,
	    const int * const gaps,
	    const int ngaps,
	    float * const buffer,
	    int& ibuffer_next_load,
	    int& ibuffer_next_unload,
	    const int buffer_size
	){
	  assert(ngaps>0);
	  for(int imin_gap=ngaps-1; imin_gap >= 0; --imin_gap){
	    for(int i=0; i<gaps[imin_gap]; ++i){
	      load_element(
		  list_next_load,
		  base_gap,
		  buffer,
		  ibuffer_next_load,
		  buffer_size
	      );

	      /* execute a partial plow, only the last plows from
	       *     imin_gap+1 onwards
	       */
	      execute_plow(
		  buffer,
		  ibuffer_next_load,
		  buffer_size,
		  gaps+imin_gap+1,   
		  ngaps-(imin_gap+1)
	      );
		  
	    }
	  }
	}



	/** @brief handles the winddown of a right blocked tile 
	 *
	 */
	void __device__ end_blocked(
	    float *& list_next_load,
	    float *& list_next_unload,
	    const int base_gap,
	    const int * gaps, // we assume that gaps are ordered first to base_gap
	    const int   ngaps,
	    float * const buffer,
	    int & ibuffer_next_load,
	    int & ibuffer_next_unload,
	    const int buffer_size,
	    const int plow_length
	){
	  int plow_end= ibuffer_next_load;
	  for(int imax_gap=ngaps-1; imax_gap>=0; --imax_gap){
	    plow_end -= gaps[imax_gap];
	    for(int i=0; i<gaps[imax_gap]; ++i){
	      plow_end +=1 ;
	      execute_plow(
		  buffer,
		  plow_end,
		  buffer_size,
		  gaps,
		  imax_gap
	      );	   
	      store_element(
		  list_next_unload,
		  base_gap,
		  buffer,
		  ibuffer_next_unload,
		  buffer_size
	      );
	    }
	  }
	}



	/**@brief wind up a tile that has a convex left border
	 *
	 * a convex left border is set up such that the first
	 *   element of the macro tile is completely localized according to the smallest gap of the tile. 
	 */
	void __device__ start_convex(
	    float *& list_next_load,
	    float *& list_next_unload,
	    const int base_gap,
	    const int * const gaps, 
	    const int   ngaps,
	    float * const buffer,
	    int& ibuffer_next_load,
	    int& ibuffer_next_unload,
	    const int buffer_size
	){
	  if(ngaps>0){
	    for(int imin_gap=ngaps-1; imin_gap >= 0; --imin_gap){
	      for(int i=0; i<gaps[imin_gap]; i++){
		load_element(list_next_load, base_gap, buffer, ibuffer_next_load, buffer_size);
		execute_plow( buffer, ibuffer_next_load, buffer_size, gaps+(imin_gap+1), ngaps-(imin_gap+1));	   
	      }
	      for(int i=0; i<gaps[imin_gap]; i++){
		load_element(list_next_load, base_gap, buffer, ibuffer_next_load, buffer_size)      ;
		execute_plow( buffer, ibuffer_next_load, buffer_size, gaps+imin_gap, ngaps-imin_gap);

		store_element(list_next_unload, base_gap, buffer, ibuffer_next_unload, buffer_size) ;
	   
	      }
	    }
	  }
	}



	/** @brief winds down a tile with a convex right end.
	 *
	 *
	 */
	void __device__ end_convex(
	    float *& list_next_load,
	    float *& list_next_unload,
	    const int base_gap,
	    const int * gaps, // we assume that gaps are ordered first to base_gap
	    const int   ngaps,
	    float *const buffer,
	    int & ibuffer_next_load,
	    int & ibuffer_next_unload,
	    const int buffer_size,
	    const int plow_footprint,
	    const int nthreads_per_chain
	){
	  // its just storing all the remaininng elements.
	  for(int i=0; i<plow_footprint-nthreads_per_chain; i++){
	    store_element(list_next_unload,
			  base_gap,
			  buffer,
			  ibuffer_next_unload,
			  buffer_size);
	  }
	}



	/** @brief execute a plow for some macro tiles with both ends being blocked. 
	 *
	 * each row of blocks handles another macro tile.
	 *   each colum handles another chain.
	 */
	template<int nthreads_per_chain=1>
	void __global__ sort_blocked_blocked(
	    float* const list,          /// pointer to the list 
	    const int list_size,        /// length of the list
	    const int first_tile_start, /// where the first tile starts
	    const int chain_offset,     /// do not handle chain_offset chains.
	    const int tile_size,        /// size of a tile
	    const int tile_skip,        /// distance between the start of a one tile to the next 
	    const int *const gaps,            /// pointer to the list of gaps
	    const int ngaps,            /// number of gaps
	    const int base_gap          /// base gap.
	){
	  // otherwise we might get problems with alignment in shared memory
	  static_assert(sizeof(int)==sizeof(float));
	  
	  using thread_tile_t = thread_tile_T<nthreads_per_chain>;
	  // memory reserved for all buffers for all chains.
	  // must be blockDim.x*buffer_size
	  extern __shared__ char memory[] ; 


	  int * gaps_buffer = reinterpret_cast<int*>(memory);
	  float * buffers = reinterpret_cast<float*>(memory+ngaps*sizeof(int));
	  copy_gaps(gaps, ngaps, gaps_buffer);
	  
	  cg::thread_block block_group = cg::this_thread_block();
	  thread_tile_t thread_tile = cg::tiled_partition<nthreads_per_chain, cg::thread_block>(block_group);
  
	      
	  const int plow_footprint = calculate_plow_footprint<nthreads_per_chain>(gaps_buffer, ngaps);
	  const int buffer_size = calculate_buffer_size_per_chain<nthreads_per_chain>(plow_footprint);
	  assert(buffer_size % nthreads_per_chain == 0);
	  // buffer of the current thread. The thread has a buffer of size
	  // buffer_size reserved.
	  float * const buffer =buffers+ buffer_size *thread_tile.meta_group_rank();
	      
	  // start of the current macro tile
	  const int current_tile_start = first_tile_start+tile_skip*blockIdx.y;
	  // index of the chain this thread handles
	  //   the chain is identified by the offset of the first element from the start of the tile.
	  const int ichain = chain_offset + blockIdx.x*thread_tile.meta_group_size() + thread_tile.meta_group_rank();

	  const int chain_start = current_tile_start + ichain;
	      
	  // end of the macro_tile.
	  // either start + tile size or list_size (as index) whatever is smaller.
	  const int macro_tile_end = (current_tile_start+tile_size) < list_size
	    ?(current_tile_start+tile_size)
	    : list_size;

	  // number of element in the current chain in the current macro tile
	  const int nelements_to_load = ((macro_tile_end - chain_start+base_gap-1)/base_gap);

	      
	  if (ichain <base_gap){
	    // we use a rotating buffer therefore we need to map the indices into [0,buffer_size)
	    // and can't directly use pointer.
	    int ibuffer_next_load = 0    ; // position in the buffer to which we load the next element.
	    int ibuffer_next_unload = 0  ; // position in the buffer from which we unload the next element. (of cours only after a preceding load).
		
	    float* list_next_load = list + current_tile_start+ichain; // position in memory to load the next float from.
	    float* list_next_unload = list_next_load; // position in memory to store the next unload to.

	    // number of steps in the advance phase
	    // each step is over all threads
	    const int nsteps = (nelements_to_load-(plow_footprint-thread_tile.num_threads()))/thread_tile.num_threads();
	    const int advance_remainder = (nelements_to_load-(plow_footprint-thread_tile.num_threads()))% nthreads_per_chain;

	    if (thread_tile.thread_rank() ==0){
	      start_blocked(
		  list_next_load,
		  list_next_unload,
		  base_gap,
		  gaps_buffer,
		  ngaps,
		  buffer,
		  ibuffer_next_load,
		  ibuffer_next_unload,
		  buffer_size
	      );
	    }
	    list_next_load = thread_tile.shfl(list_next_load, 0) + thread_tile.thread_rank()*base_gap;
	    list_next_unload = thread_tile.shfl(list_next_unload,0)+ thread_tile.thread_rank()*base_gap;
	    ibuffer_next_load = thread_tile.shfl(ibuffer_next_load,0)+thread_tile.thread_rank();
	    ibuffer_next_unload = thread_tile.shfl(ibuffer_next_unload,0)+thread_tile.thread_rank();
	    
	    for (int istep=0; istep < nsteps  ; istep++){
	      lockstep_advance_plow<nthreads_per_chain>(
		  thread_tile,
		  list_next_load,
		  list_next_unload,
		  base_gap,
		  gaps_buffer,
		  ngaps,
		  buffer,
		  ibuffer_next_load,
		  ibuffer_next_unload,
		  buffer_size
	      );
	    }

	    if(thread_tile.thread_rank() == 0){
	      for(int istep=0; istep<advance_remainder;++istep  ){
		advance_plow(
		    list_next_load,
		    list_next_unload,
		    base_gap,
		    gaps_buffer,
		    ngaps,
		    buffer,
		    ibuffer_next_load,
		    ibuffer_next_unload,
		    buffer_size
		);
	      }
	      end_blocked(
		  list_next_load,
		  list_next_unload,
		  base_gap,
		  gaps_buffer,
		  ngaps,
		  buffer,
		  ibuffer_next_load,
		  ibuffer_next_unload,
		  buffer_size,
		  plow_footprint
	      );
	    }
	  }
	}



	/** @brief execute a plow for some macro tiles.  
	 *
	 * each row of blocks handles another macro tile.
	 *   each thread handles another chain.
	 *  note that convex borders require access to elements outside the tile.
	 */
	template<int nthreads_per_chain=1>
	void __global__ sort_convex_convex(
	    float * const list,          /// pointer to the list 
	    const int list_size,        /// length of the list
	    const int first_tile_start, /// where the first tile starts 
	    const int chain_offset,     /// do not handle chain_offset chains.
	    const int tile_size,        /// size of a tile
	    const int tile_skip,        /// distance between the start of a one tile to the next 
	    const int * const gaps,            /// pointer to the list of gaps
	    const int ngaps,            /// number of gaps
	    const int base_gap          /// base gap.
	){

	  // this assumption allows us 
	  static_assert(sizeof(float)==sizeof(int));

	  using thread_tile_t = thread_tile_T<nthreads_per_chain>;
	  // memory reserved for all buffers for all chains.
	  // must be blockDim.x*buffer_size
	  extern __shared__ char memory[] ; 


	  int * gaps_buffer = reinterpret_cast<int*>(memory);
	  float * buffers = reinterpret_cast<float*>(memory+ngaps*sizeof(int));
	  copy_gaps(gaps, ngaps, gaps_buffer);
	  
	  cg::thread_block block_group = cg::this_thread_block();
	  thread_tile_t thread_tile = cg::tiled_partition<nthreads_per_chain, cg::thread_block>(block_group);
  
	      
	  const int plow_footprint = calculate_plow_footprint<nthreads_per_chain>(gaps_buffer, ngaps);
	  const int buffer_size = calculate_buffer_size_per_chain<nthreads_per_chain>(plow_footprint);
	  assert(buffer_size % nthreads_per_chain == 0);
	  // buffer of the current thread. The thread has a buffer of size
	  // buffer_size reserved.
	  float * const buffer =buffers+ buffer_size *thread_tile.meta_group_rank();
	      
	  // start of the current macro tile
	  const int current_tile_start = first_tile_start+tile_skip*blockIdx.y;
	  // index of the chain this thread handles
	  //   the chain is identified by the offset of the first element from the start of the tile.
	  const int ichain = chain_offset + blockIdx.x*thread_tile.meta_group_size() + thread_tile.meta_group_rank();

	  const int chain_start = current_tile_start + ichain;
	      
	  // end of the macro_tile.
	  // either start + tile size or list_size (as index) whatever is smaller.
	  const int macro_tile_end = (current_tile_start+tile_size) < list_size
	    ?(current_tile_start+tile_size)
	    : list_size;

	  // number of element in the current chain in the current macro tile
	  const int nelements_to_load = ((macro_tile_end - chain_start+base_gap-1)/base_gap);



	      
	  if (ichain <base_gap){
	    // we use a rotating buffer therefore we need to map the indices into [0,buffer_size)
	    // and can't directly use pointer.
	    int ibuffer_next_load = 0    ; 
	    int ibuffer_next_unload = 0  ; 
		
	    float* list_next_load = list + current_tile_start+ichain - (plow_footprint-nthreads_per_chain)*base_gap; 
	    float* list_next_unload = list_next_load; 

	    // number of steps in the advance phase
	    const int nsteps = nelements_to_load/nthreads_per_chain;
	    const int advance_remainder = (nelements_to_load)% nthreads_per_chain;

	    if (thread_tile.thread_rank() ==0){
	      start_convex(
		  list_next_load,
		  list_next_unload,
		  base_gap,
		  gaps_buffer,
		  ngaps,
		  buffer,
		  ibuffer_next_load,
		  ibuffer_next_unload,
		  buffer_size
	      );
	    }
	    list_next_load = thread_tile.shfl(list_next_load, 0) + thread_tile.thread_rank()*base_gap;
	    list_next_unload = thread_tile.shfl(list_next_unload,0)+ thread_tile.thread_rank()*base_gap;
	    ibuffer_next_load = thread_tile.shfl(ibuffer_next_load,0)+thread_tile.thread_rank();
	    ibuffer_next_unload = thread_tile.shfl(ibuffer_next_unload,0)+thread_tile.thread_rank();
	    
	    for (int istep=0; istep < nsteps  ; istep++){
	      lockstep_advance_plow<nthreads_per_chain>(
		  thread_tile,
		  list_next_load,
		  list_next_unload,
		  base_gap,
		  gaps_buffer,
		  ngaps,
		  buffer,
		  ibuffer_next_load,
		  ibuffer_next_unload,
		  buffer_size
	      );
	    }

	    if(thread_tile.thread_rank() == 0){
	      for(int istep=0; istep<advance_remainder;++istep  ){
		advance_plow(
		    list_next_load,
		    list_next_unload,
		    base_gap,
		    gaps_buffer,
		    ngaps,
		    buffer,
		    ibuffer_next_load,
		    ibuffer_next_unload,
		    buffer_size
		);
	      }
	      end_convex(
		  list_next_load,
		  list_next_unload,
		  base_gap,
		  gaps_buffer,
		  ngaps,
		  buffer,
		  ibuffer_next_load,
		  ibuffer_next_unload,
		  buffer_size,
		  plow_footprint,
		  nthreads_per_chain
	      );
	    }
	  }

	}

	
      } // namespace



      int plow_footprint(
	  const int * const  relative_gaps,
	  const int nrelative_gaps,
	  const int nthreads_per_chain
      ){
	switch(nthreads_per_chain){
	case 1:
	  {
	    constexpr int nthreads_per_chain_ = 1;
	    return calculate_plow_footprint<nthreads_per_chain_>(
		relative_gaps,
		nrelative_gaps);
	  }
	  break;
	case 2:
	  {
	    constexpr int nthreads_per_chain_ = 2;
	    return calculate_plow_footprint<nthreads_per_chain_>(
		relative_gaps,
		nrelative_gaps);
	  }
	  break;
	case 4:
	  {
	    constexpr int nthreads_per_chain_ = 4;
	    return calculate_plow_footprint<nthreads_per_chain_>(
		relative_gaps,
		nrelative_gaps);
	  }
	  break;
	case 8:
	  {
	    constexpr int nthreads_per_chain_ = 8;
	    return calculate_plow_footprint<nthreads_per_chain_>(
		relative_gaps,
		nrelative_gaps);
	  }
	  break;
	case 16:
	  {
	    constexpr int nthreads_per_chain_ = 16;
	    return calculate_plow_footprint<nthreads_per_chain_>(
		relative_gaps,
		nrelative_gaps);
	  }
	  break;
	case 32:
	  {
	    constexpr int nthreads_per_chain_ = 32;
	    return calculate_plow_footprint<nthreads_per_chain_>(
		relative_gaps,
		nrelative_gaps);
	  }
	  break;

	default:
	  throw std::exception();// we arent perpared for other nthreads_per_chain
	}
      }

      

      int calculate_total_buffer_size_bytes(
	  const int * const gaps,
	  const int  ngaps,
	  const int nthreads_per_chain,
	  const int nchains_per_block
      ){
	static_assert(sizeof(float)==sizeof(int));
	const int the_plow_footprint = plow_footprint(gaps, ngaps,nthreads_per_chain);
	int total_buffer_size_elements =0;
	switch(nthreads_per_chain){
	case 1:
	  {
	    constexpr int nthreads_per_chain_ = 1;
	    total_buffer_size_elements =  calculate_buffer_size_per_chain<nthreads_per_chain_>(the_plow_footprint);
	  }
	  break;
	case 2:
	  {
	    constexpr int nthreads_per_chain_ = 2;
	    total_buffer_size_elements =  calculate_buffer_size_per_chain<nthreads_per_chain_>(the_plow_footprint);
	  }
	  break;
	case 4:
	  {
	    constexpr int nthreads_per_chain_ = 4;
	    total_buffer_size_elements =  calculate_buffer_size_per_chain<nthreads_per_chain_>(the_plow_footprint);
	  }
	  break;
	case 8:
	  {
	    constexpr int nthreads_per_chain_ = 8;
	    total_buffer_size_elements =  calculate_buffer_size_per_chain<nthreads_per_chain_>(the_plow_footprint);
	  }
	  break;
	case 16:
	  {
	    constexpr int nthreads_per_chain_ = 16;
	    total_buffer_size_elements =  calculate_buffer_size_per_chain<nthreads_per_chain_>(the_plow_footprint);
	  }
	  break;
	case 32:
	  {
	    constexpr int nthreads_per_chain_ = 32;
	    total_buffer_size_elements =  calculate_buffer_size_per_chain<nthreads_per_chain_>(the_plow_footprint);
	  }
	  break;
	default:
	  throw std::exception();
	}
	return total_buffer_size_elements*nchains_per_block*sizeof(float)
	  +ngaps*sizeof(int);
      }


      void sort_plow_blocked_blocked(
	  cudaStream_t stream,
	  float* const list,
	  const int list_size,
	  const int base_gap,
	  int* const relative_gaps,
	  const int* const relative_gaps_host,
	  const int nrelative_gaps,
	  const MacroTileSeries tile_series,
	  const int chain_offset,
	  const int nchains_per_block,
	  const int nthreads_per_chain,
	  const dim3 grid
      ){
	switch(nthreads_per_chain){

	case 1:
	  {
	    constexpr int nthreads = 1;
	    const int shared_memory=
	      calculate_total_buffer_size_bytes(
		  relative_gaps_host,
		  nrelative_gaps,
		  nthreads,
		  nchains_per_block
	      );
	    sort_blocked_blocked<nthreads>
	      <<<
		grid,
		  nchains_per_block*nthreads_per_chain,
		  shared_memory,
		  stream
		  >>>
	      (
		  list,
		  list_size,
		  tile_series.first_tile_start,
		  chain_offset,
		  tile_series.tile_size,
		  tile_series.tile_skip,
		  relative_gaps,
		  nrelative_gaps,
		  base_gap
	      );
	  }
	  break;
	case 2:
	  {
	    constexpr int nthreads = 2;
	    const int shared_memory=
	      calculate_total_buffer_size_bytes(
		  relative_gaps_host,
		  nrelative_gaps,
		  nthreads,
		  nchains_per_block
	      );
	    sort_blocked_blocked<nthreads>
	      <<<
		grid,
		  nchains_per_block*nthreads_per_chain,
		  shared_memory,
		  stream
		  >>>
	      (
		  list,
		  list_size,
		  tile_series.first_tile_start,
		  chain_offset,
		  tile_series.tile_size,
		  tile_series.tile_skip,
		  relative_gaps,
		  nrelative_gaps,
		  base_gap
	      );
	  }
	  break;
	case 4:
	  {
	    constexpr int nthreads = 4;
	    const int shared_memory=
	      calculate_total_buffer_size_bytes(
		  relative_gaps_host,
		  nrelative_gaps,
		  nthreads,
		  nchains_per_block
	      );
	    sort_blocked_blocked<nthreads>
	      <<<
		grid,
		  nchains_per_block*nthreads_per_chain,
		  shared_memory,
		  stream
		  >>>
	      (
		  list,
		  list_size,
		  tile_series.first_tile_start,
		  chain_offset,
		  tile_series.tile_size,
		  tile_series.tile_skip,
		  relative_gaps,
		  nrelative_gaps,
		  base_gap
	      );
	  }
	  break;
	case 8:
	  {
	    constexpr int nthreads = 8;
	    const int shared_memory=
	      calculate_total_buffer_size_bytes(
		  relative_gaps_host,
		  nrelative_gaps,
		  nthreads,
		  nchains_per_block
	      );
	    sort_blocked_blocked<nthreads>
	      <<<
		grid,
		  nchains_per_block*nthreads_per_chain,
		  shared_memory,
		  stream
		  >>>
	      (
		  list,
		  list_size,
		  tile_series.first_tile_start,
		  chain_offset,
		  tile_series.tile_size,
		  tile_series.tile_skip,
		  relative_gaps,
		  nrelative_gaps,
		  base_gap
	      );
	  }
	  break;
	case 16:
	  {
	    constexpr int nthreads = 16;
	    const int shared_memory=
	      calculate_total_buffer_size_bytes(
		  relative_gaps_host,
		  nrelative_gaps,
		  nthreads,
		  nchains_per_block
	      );
	    sort_blocked_blocked<nthreads>
	      <<<
		grid,
		  nchains_per_block*nthreads_per_chain,
		  shared_memory,
		  stream
		  >>>
	      (
		  list,
		  list_size,
		  tile_series.first_tile_start,
		  chain_offset,
		  tile_series.tile_size,
		  tile_series.tile_skip,
		  relative_gaps,
		  nrelative_gaps,
		  base_gap
	      );
	  }
	  break;
	case 32:
	  {
	    constexpr int nthreads = 32;
	    const int shared_memory=
	      calculate_total_buffer_size_bytes(
		  relative_gaps_host,
		  nrelative_gaps,
		  nthreads,
		  nchains_per_block
	      );
 sort_blocked_blocked<nthreads>
	      <<<
		grid,
		  nchains_per_block*nthreads_per_chain,
		  shared_memory,
		  stream
		  >>>
	      (
		  list,
		  list_size,
		  tile_series.first_tile_start,
		  chain_offset,
		  tile_series.tile_size,
		  tile_series.tile_skip,
		  relative_gaps,
		  nrelative_gaps,
		  base_gap
	      );
	  }
	  break;
	default:
	  throw std::exception();
	}	
      }
    

    
      void sort_plow_convex_convex(
	  cudaStream_t stream,
	  float* const list,
	  const int list_size,
	  const int base_gap,
	  int* const relative_gaps,
	  const int* const relative_gaps_host,
	  const int nrelative_gaps,
	  const MacroTileSeries tile_series,
	  const int chain_offset,
	  const int nchains_per_block,
	  const int nthreads_per_chain,
	  const dim3 grid
      ){
	switch(nthreads_per_chain){     	case 1:
	  {
	    constexpr int nthreads = 1;
	    const int shared_memory=
	      calculate_total_buffer_size_bytes(
			  relative_gaps_host,
		  nrelative_gaps,
		  nthreads,
		  nchains_per_block
      );
	    sort_convex_convex<nthreads>
	      <<<
		grid,
		  nchains_per_block*nthreads_per_chain,
		  shared_memory,
		  stream
		  >>>
	      (
		  list,
		  list_size,
		  tile_series.first_tile_start,
		  chain_offset,
		  tile_series.tile_size,
		  tile_series.tile_skip,
		  relative_gaps,
		  nrelative_gaps,
		  base_gap
	      );
	  }
	  break;
	case 2:
	  {
	    constexpr int nthreads = 2;
	    const int shared_memory=
	      calculate_total_buffer_size_bytes(
		  relative_gaps_host,
		  nrelative_gaps,
		  nthreads,
		  nchains_per_block
	      );
	    sort_convex_convex<nthreads>
	      <<<
		grid,
		  nchains_per_block*nthreads_per_chain,
		  shared_memory,
		  stream
		  >>>
	      (
		  list,
		  list_size,
		  tile_series.first_tile_start,
		  chain_offset,
		  tile_series.tile_size,
		  tile_series.tile_skip,
		  relative_gaps,
		  nrelative_gaps,
		  base_gap
	      );
	  }
	  break;
	case 4:
	  {
	    constexpr int nthreads = 4;
	    const int shared_memory=
	      calculate_total_buffer_size_bytes(
		  relative_gaps_host,
		  nrelative_gaps,
		  nthreads,
		  nchains_per_block
	      );
	    sort_convex_convex<nthreads>
	      <<<
		grid,
		  nchains_per_block*nthreads_per_chain,
		  shared_memory,
		  stream
		  >>>
	      (
		  list,
		  list_size,
		  tile_series.first_tile_start,
		  chain_offset,
		  tile_series.tile_size,
		  tile_series.tile_skip,
		  relative_gaps,
		  nrelative_gaps,
		  base_gap
	      );
	  }
	  break;
	case 8:
	  {
	    constexpr int nthreads = 8;
	    const int shared_memory=
	      calculate_total_buffer_size_bytes(
		  relative_gaps_host,
		  nrelative_gaps,
		  nthreads,
		  nchains_per_block
	      );
	    sort_convex_convex<nthreads>
	      <<<
		grid,
		  nchains_per_block*nthreads_per_chain,
		  shared_memory,
		  stream
		  >>>
	      (
		  list,
		  list_size,
		  tile_series.first_tile_start,
		  chain_offset,
		  tile_series.tile_size,
		  tile_series.tile_skip,
		  relative_gaps,
		  nrelative_gaps,
		  base_gap
	      );
	  }
	  break;
	case 16:
	  {
	    constexpr int nthreads = 16;
	    const int shared_memory=
	      calculate_total_buffer_size_bytes(
		  relative_gaps_host,
		  nrelative_gaps,
		  nthreads,
		  nchains_per_block
	      );
	    sort_convex_convex<nthreads>
	      <<<
		grid,
		  nchains_per_block*nthreads_per_chain,
		  shared_memory,
		  stream
		  >>>
	      (
		  list,
		  list_size,
		  tile_series.first_tile_start,
		  chain_offset,
		  tile_series.tile_size,
		  tile_series.tile_skip,
		  relative_gaps,
		  nrelative_gaps,
		  base_gap
	      );
	  }
	  break;
	case 32:
	  {
	    constexpr int nthreads = 32;
	    const int shared_memory=
	      calculate_total_buffer_size_bytes(
		  relative_gaps_host,
		  nrelative_gaps,
		  nthreads,
		  nchains_per_block
	      );
	    sort_convex_convex<nthreads>
	      <<<
		grid,
		  nchains_per_block*nthreads_per_chain,
		  shared_memory,
		  stream
		  >>>
	      (
		  list,
		  list_size,
		  tile_series.first_tile_start,
		  chain_offset,
		  tile_series.tile_size,
		  tile_series.tile_skip,
		  relative_gaps,
		  nrelative_gaps,
		  base_gap
	      );
	  }
	  break;
	default:
	  throw std::exception();
	}	      
      }
    }// namespace simple_configuration

    namespace unbuffered_gaps{
      namespace {
	namespace cg = cooperative_groups;



	template <int thread_block_tile_size>
	using thread_tile_T = cg::template thread_block_tile<thread_block_tile_size , cg::thread_block> ;
	


	/** @brief load a single element from the list into the buffer 
	 *
	 * loads an element and updates list_next_load and ibuffer_next_load
	 */
	__device__ void load_element(
	    float *& list_next_load,
	    const int base_gap,
	    float  * const   buffer,
	    int& ibuffer_next_load,
	    const int  buffer_size
	){
	  *(buffer + ibuffer_next_load) = *list_next_load;
	  list_next_load  = list_next_load+base_gap;
	  ibuffer_next_load = add_to_index(ibuffer_next_load,1, buffer_size);
	}



	/** @brief load a single element from the list intothe buffer 
	 *
	 * loads an element and updates list_next_load and ibuffer_next_load
	 */
	template<int nthreads_per_chain>
	__device__ void lockstep_load_element(
	    thread_tile_T<nthreads_per_chain> thread_tile,
	    float *& list_next_load,
	    const int base_gap,
	    float * const  buffer,
	    int& ibuffer_next_load,
	    int  buffer_size
	){
	  *(buffer + ibuffer_next_load) = *list_next_load;
	  list_next_load  = list_next_load+base_gap*thread_tile.num_threads();
	  ibuffer_next_load = add_to_index(ibuffer_next_load,thread_tile.num_threads(), buffer_size);
	  thread_tile.sync();
	}



	/** @brief store a single element to the list into the buffer.
	 *
	 * stores an element and updates 
	 */
	void __device__ store_element(
	    float *& list_next_unload,
	    const int base_gap,
	    const float * const  buffer,
	    int& ibuffer_next_unload,
	    const int buffer_size
	){
	  *list_next_unload = *(buffer + ibuffer_next_unload) ;
	  list_next_unload  = list_next_unload+base_gap;
	  ibuffer_next_unload = add_to_index(ibuffer_next_unload,1, buffer_size);
	}



	/** @brief store a single element to the list into the buffer.
	 *
	 * stores an element and updates 
	 */
	template<int nthreads_per_chain>
	void __device__ lockstep_store_element(
	    thread_tile_T<nthreads_per_chain> thread_tile,
	    float *& list_next_unload,
	    int base_gap,
	    float *  buffer,
	    int& ibuffer_next_unload,
	    int buffer_size
	){
	  *list_next_unload = *(buffer + ibuffer_next_unload) ;
	  list_next_unload  = list_next_unload+base_gap*thread_tile.num_threads();
	  ibuffer_next_unload = add_to_index(ibuffer_next_unload,thread_tile.num_threads(), buffer_size);
	  thread_tile.sync();
	}



	/** @brief  execute the gaps in a plow.
	 *
	 * can also be used for a partial plow.
	 */
	void __device__ execute_plow(
	    float * const buffer,
	    const int ilast_offset, // one after the upper offset of the first  gap to be executed
	    const int buffer_size,
	    const int * const gaps,
	    const int ngaps
	){
	      
	  int upper_offset = sub_from_index(ilast_offset,1,buffer_size) ;
	  for(int igap=ngaps-1; igap >=0; --igap){
	    const int lower_offset = sub_from_index(upper_offset,gaps[igap],buffer_size);
	    compare_exchange_kernel(buffer+lower_offset, buffer+upper_offset);
	    upper_offset = lower_offset;
	  }
	}



	/** @brief  execute the gaps in a plow.
	 *
	 * can also be used for a partial plow.
	 */
	template<int nthreads_per_chain>
	void __device__ lockstep_execute_plow(
	    thread_tile_T<nthreads_per_chain> thread_tile,
	    float * const buffer,
	    const int ilast_offset, // one after the upper offset of the first  gap to be executed
	    const int buffer_size,
	    const int * const gaps,
	    const int ngaps
	){
	      
	  int upper_offset = sub_from_index(ilast_offset,thread_tile.num_threads(),buffer_size) ;
	  for(int igap=ngaps-1; igap >=0; --igap){
	    const int lower_offset = sub_from_index(upper_offset,gaps[igap],buffer_size);
	    lockstep_compare_exchange_kernel(thread_tile,buffer+lower_offset, buffer+upper_offset);
	    upper_offset = lower_offset;
	  }
	}


	/** @brief calculates the size of the plow in the shared buffer.
	 *
	 * 
	 */
	template<int nthreads_per_chain=1>
	__device__ __host__ int calculate_plow_footprint(
	    const int* const  gaps,
	    const int ngaps
	){
	  //for this configuration the plow footprint is simply the sum of gaps plus the number of threads per chain.  
	  int footprint = nthreads_per_chain;
	  for (int igap=0; igap < ngaps; ++igap){
	    footprint += gaps[igap];
	  }
	  return footprint;
	}

   

	/** @brief advance the plow a single element
	 *
	 */
	void __device__ advance_plow(
	    float *& list_next_load,
	    float *& list_next_unload,
	    const int base_gap,
	    const int  * const gaps, // we assume that gaps are ordered first to base_gap
	    const int   ngaps,
	    float * const buffer,
	    int& ibuffer_next_load,
	    int& ibuffer_next_unload,
	    const int buffer_size
	){
	  load_element(list_next_load, base_gap, buffer, ibuffer_next_load, buffer_size);
	  execute_plow(buffer, ibuffer_next_load,buffer_size, gaps, ngaps);
	  store_element(list_next_unload, base_gap, buffer, ibuffer_next_unload, buffer_size);
	}



	/** @brief advance the plow a nthreads_per_chain elements syncing 
	 *
	 */
	template<int nthreads_per_chain>
	void __device__ lockstep_advance_plow(
	    thread_tile_T<nthreads_per_chain> thread_tile,
	    float *& list_next_load,
	    float *& list_next_unload,
	    const int base_gap,
	    const int * const gaps, // we assume that gaps are ordered first to base_gap
	    const int   ngaps,
	    float * const buffer,
	    int& ibuffer_next_load,
	    int& ibuffer_next_unload,
	    const int buffer_size
	){
	  lockstep_load_element<nthreads_per_chain>( thread_tile,list_next_load, base_gap, buffer, ibuffer_next_load, buffer_size);
	  lockstep_execute_plow<nthreads_per_chain>(thread_tile, buffer, ibuffer_next_load,buffer_size, gaps, ngaps);
	  lockstep_store_element<nthreads_per_chain>(thread_tile,list_next_unload, base_gap, buffer, ibuffer_next_unload, buffer_size);
	}



	/** @brief wind up of a left blocked macro tile.
	 *
	 */
	void __device__ start_blocked(
	    float*& list_next_load,
	    float*& list_next_unload,
	    const int base_gap,
	    const int * const gaps,
	    const int ngaps,
	    float * const buffer,
	    int& ibuffer_next_load,
	    int& ibuffer_next_unload,
	    const int buffer_size
	){
	  assert(ngaps>0);
	  for(int imin_gap=ngaps-1; imin_gap >= 0; --imin_gap){
	    for(int i=0; i<gaps[imin_gap]; ++i){
	      load_element(
		  list_next_load,
		  base_gap,
		  buffer,
		  ibuffer_next_load,
		  buffer_size
	      );

	      /* execute a partial plow, only the last plows from
	       *     imin_gap+1 onwards
	       */
	      execute_plow(
		  buffer,
		  ibuffer_next_load,
		  buffer_size,
		  gaps+imin_gap+1,   
		  ngaps-(imin_gap+1)
	      );
		  
	    }
	  }
	}



	/** @brief handles the winddown of a right blocked tile 
	 *
	 */
	void __device__ end_blocked(
	    float *& list_next_load,
	    float *& list_next_unload,
	    const int base_gap,
	    const int * gaps, // we assume that gaps are ordered first to base_gap
	    const int   ngaps,
	    float * const buffer,
	    int & ibuffer_next_load,
	    int & ibuffer_next_unload,
	    const int buffer_size,
	    const int plow_length
	){
	  int plow_end= ibuffer_next_load;
	  for(int imax_gap=ngaps-1; imax_gap>=0; --imax_gap){
	    plow_end -= gaps[imax_gap];
	    for(int i=0; i<gaps[imax_gap]; ++i){
	      plow_end +=1 ;
	      execute_plow(
		  buffer,
		  plow_end,
		  buffer_size,
		  gaps,
		  imax_gap
	      );	   
	      store_element(
		  list_next_unload,
		  base_gap,
		  buffer,
		  ibuffer_next_unload,
		  buffer_size
	      );
	    }
	  }
	}



	/**@brief wind up a tile that has a convex left border
	 *
	 * a convex left border is set up such that the first
	 *   element of the macro tile is completely localized according to the smallest gap of the tile. 
	 */
	void __device__ start_convex(
	    float *& list_next_load,
	    float *& list_next_unload,
	    const int base_gap,
	    const int * const gaps, 
	    const int   ngaps,
	    float * const buffer,
	    int& ibuffer_next_load,
	    int& ibuffer_next_unload,
	    const int buffer_size
	){
	  if(ngaps>0){
	    for(int imin_gap=ngaps-1; imin_gap >= 0; --imin_gap){
	      for(int i=0; i<gaps[imin_gap]; i++){
		load_element(list_next_load, base_gap, buffer, ibuffer_next_load, buffer_size);
		execute_plow( buffer, ibuffer_next_load, buffer_size, gaps+(imin_gap+1), ngaps-(imin_gap+1));	   
	      }
	      for(int i=0; i<gaps[imin_gap]; i++){
		load_element(list_next_load, base_gap, buffer, ibuffer_next_load, buffer_size)      ;
		execute_plow( buffer, ibuffer_next_load, buffer_size, gaps+imin_gap, ngaps-imin_gap);

		store_element(list_next_unload, base_gap, buffer, ibuffer_next_unload, buffer_size) ;
	   
	      }
	    }
	  }
	}



	/** @brief winds down a tile with a convex right end.
	 *
	 *
	 */
	void __device__ end_convex(
	    float *& list_next_load,
	    float *& list_next_unload,
	    const int base_gap,
	    const int * gaps, // we assume that gaps are ordered first to base_gap
	    const int   ngaps,
	    float *const buffer,
	    int & ibuffer_next_load,
	    int & ibuffer_next_unload,
	    const int buffer_size,
	    const int plow_footprint,
	    const int nthreads_per_chain
	){
	  // its just storing all the remaininng elements.
	  for(int i=0; i<plow_footprint-nthreads_per_chain; i++){
	    store_element(list_next_unload,
			  base_gap,
			  buffer,
			  ibuffer_next_unload,
			  buffer_size);
	  }
	}



	/** @brief execute a plow for some macro tiles with both ends being blocked. 
	 *
	 * each row of blocks handles another macro tile.
	 *   each colum handles another chain.
	 */
	template<int nthreads_per_chain=1>
	void __global__ sort_blocked_blocked(
	    float* const list,          /// pointer to the list 
	    const int list_size,        /// length of the list
	    const int first_tile_start, /// where the first tile starts
	    const int chain_offset,     /// do not handle chain_offset chains.
	    const int tile_size,        /// size of a tile
	    const int tile_skip,        /// distance between the start of a one tile to the next 
	    const int *const gaps,            /// pointer to the list of gaps
	    const int ngaps,            /// number of gaps
	    const int base_gap          /// base gap.
	){
	  using thread_tile_t = thread_tile_T<nthreads_per_chain>;
	  // memory reserved for all buffers for all chains.
	  // must be blockDim.x*buffer_size
	  extern __shared__ float buffers []; 

	  cg::thread_block block_group = cg::this_thread_block();
	  thread_tile_t thread_tile = cg::tiled_partition<nthreads_per_chain, cg::thread_block>(block_group);
  
	      
	  const int plow_footprint = calculate_plow_footprint<nthreads_per_chain>(gaps, ngaps);
	  const int buffer_size = calculate_buffer_size_per_chain<nthreads_per_chain>(plow_footprint);
	  assert(buffer_size % nthreads_per_chain == 0);
	  // buffer of the current thread. The thread has a buffer of size
	  // buffer_size reserved.
	  float * const buffer =buffers+ buffer_size *thread_tile.meta_group_rank();
	      
	  // start of the current macro tile
	  const int current_tile_start = first_tile_start+tile_skip*blockIdx.y;
	  // index of the chain this thread handles
	  //   the chain is identified by the offset of the first element from the start of the tile.
	  const int ichain = chain_offset + blockIdx.x*thread_tile.meta_group_size() + thread_tile.meta_group_rank();

	  const int chain_start = current_tile_start + ichain;
	      
	  // end of the macro_tile.
	  // either start + tile size or list_size (as index) whatever is smaller.
	  const int macro_tile_end = (current_tile_start+tile_size) < list_size
	    ?(current_tile_start+tile_size)
	    : list_size;

	  // number of element in the current chain in the current macro tile
	  const int nelements_to_load = ((macro_tile_end - chain_start+base_gap-1)/base_gap);

	      
	  if (ichain <base_gap){
	    // we use a rotating buffer therefore we need to map the indices into [0,buffer_size)
	    // and can't directly use pointer.
	    int ibuffer_next_load = 0    ; // position in the buffer to which we load the next element.
	    int ibuffer_next_unload = 0  ; // position in the buffer from which we unload the next element. (of cours only after a preceding load).
		
	    float* list_next_load = list + current_tile_start+ichain; // position in memory to load the next float from.
	    float* list_next_unload = list_next_load; // position in memory to store the next unload to.

	    // number of steps in the advance phase
	    // each step is over all threads
	    const int nsteps = (nelements_to_load-(plow_footprint-thread_tile.num_threads()))/thread_tile.num_threads();
	    const int advance_remainder = (nelements_to_load-(plow_footprint-thread_tile.num_threads()))% nthreads_per_chain;

	    if (thread_tile.thread_rank() ==0){
	      start_blocked(
		  list_next_load,
		  list_next_unload,
		  base_gap,
		  gaps,
		  ngaps,
		  buffer,
		  ibuffer_next_load,
		  ibuffer_next_unload,
		  buffer_size
	      );
	    }
	    list_next_load = thread_tile.shfl(list_next_load, 0) + thread_tile.thread_rank()*base_gap;
	    list_next_unload = thread_tile.shfl(list_next_unload,0)+ thread_tile.thread_rank()*base_gap;
	    ibuffer_next_load = thread_tile.shfl(ibuffer_next_load,0)+thread_tile.thread_rank();
	    ibuffer_next_unload = thread_tile.shfl(ibuffer_next_unload,0)+thread_tile.thread_rank();
	    
	    for (int istep=0; istep < nsteps  ; istep++){
	      lockstep_advance_plow<nthreads_per_chain>(
		  thread_tile,
		  list_next_load,
		  list_next_unload,
		  base_gap,
		  gaps,
		  ngaps,
		  buffer,
		  ibuffer_next_load,
		  ibuffer_next_unload,
		  buffer_size
	      );
	    }

	    if(thread_tile.thread_rank() == 0){
	      for(int istep=0; istep<advance_remainder;++istep  ){
		advance_plow(
		    list_next_load,
		    list_next_unload,
		    base_gap,
		    gaps,
		    ngaps,
		    buffer,
		    ibuffer_next_load,
		    ibuffer_next_unload,
		    buffer_size
		);
	      }
	      end_blocked(
		  list_next_load,
		  list_next_unload,
		  base_gap,
		  gaps,
		  ngaps,
		  buffer,
		  ibuffer_next_load,
		  ibuffer_next_unload,
		  buffer_size,
		  plow_footprint
	      );
	    }
	  }
	}



	/** @brief execute a plow for some macro tiles.  
	 *
	 * each row of blocks handles another macro tile.
	 *   each thread handles another chain.
	 *  note that convex borders require access to elements outside the tile.
	 */
	template<int nthreads_per_chain=1>
	void __global__ sort_convex_convex(
	    float * const list,          /// pointer to the list 
	    const int list_size,        /// length of the list
	    const int first_tile_start, /// where the first tile starts 
	    const int chain_offset,     /// do not handle chain_offset chains.
	    const int tile_size,        /// size of a tile
	    const int tile_skip,        /// distance between the start of a one tile to the next 
	    const int * const gaps,            /// pointer to the list of gaps
	    const int ngaps,            /// number of gaps
	    const int base_gap          /// base gap.
	){
	  
	  using thread_tile_t = thread_tile_T<nthreads_per_chain>;
	  // memory reserved for all buffers for all chains.
	  // must be blockDim.x*buffer_size
	  extern __shared__ float buffers []; 

	  cg::thread_block block_group = cg::this_thread_block();
	  thread_tile_t thread_tile = cg::tiled_partition<nthreads_per_chain, cg::thread_block>(block_group);
  
	      
	  const int plow_footprint = calculate_plow_footprint<nthreads_per_chain>(gaps, ngaps);
	  const int buffer_size = calculate_buffer_size_per_chain<nthreads_per_chain>(plow_footprint);
	  assert(buffer_size % nthreads_per_chain == 0);
	  // buffer of the current thread. The thread has a buffer of size
	  // buffer_size reserved.
	  float * const buffer =buffers+ buffer_size *thread_tile.meta_group_rank();
	      
	  // start of the current macro tile
	  const int current_tile_start = first_tile_start+tile_skip*blockIdx.y;
	  // index of the chain this thread handles
	  //   the chain is identified by the offset of the first element from the start of the tile.
	  const int ichain = chain_offset + blockIdx.x*thread_tile.meta_group_size() + thread_tile.meta_group_rank();

	  const int chain_start = current_tile_start + ichain;
	      
	  // end of the macro_tile.
	  // either start + tile size or list_size (as index) whatever is smaller.
	  const int macro_tile_end = (current_tile_start+tile_size) < list_size
	    ?(current_tile_start+tile_size)
	    : list_size;

	  // number of element in the current chain in the current macro tile
	  const int nelements_to_load = ((macro_tile_end - chain_start+base_gap-1)/base_gap);



	      
	  if (ichain <base_gap){
	    // we use a rotating buffer therefore we need to map the indices into [0,buffer_size)
	    // and can't directly use pointer.
	    int ibuffer_next_load = 0    ; 
	    int ibuffer_next_unload = 0  ; 
		
	    float* list_next_load = list + current_tile_start+ichain - (plow_footprint-nthreads_per_chain)*base_gap; 
	    float* list_next_unload = list_next_load; 

	    // number of steps in the advance phase
	    const int nsteps = nelements_to_load/nthreads_per_chain;
	    const int advance_remainder = (nelements_to_load)% nthreads_per_chain;

	    if (thread_tile.thread_rank() ==0){
	      start_convex(
		  list_next_load,
		  list_next_unload,
		  base_gap,
		  gaps,
		  ngaps,
		  buffer,
		  ibuffer_next_load,
		  ibuffer_next_unload,
		  buffer_size
	      );
	    }
	    list_next_load = thread_tile.shfl(list_next_load, 0) + thread_tile.thread_rank()*base_gap;
	    list_next_unload = thread_tile.shfl(list_next_unload,0)+ thread_tile.thread_rank()*base_gap;
	    ibuffer_next_load = thread_tile.shfl(ibuffer_next_load,0)+thread_tile.thread_rank();
	    ibuffer_next_unload = thread_tile.shfl(ibuffer_next_unload,0)+thread_tile.thread_rank();
	    
	    for (int istep=0; istep < nsteps  ; istep++){
	      lockstep_advance_plow<nthreads_per_chain>(
		  thread_tile,
		  list_next_load,
		  list_next_unload,
		  base_gap,
		  gaps,
		  ngaps,
		  buffer,
		  ibuffer_next_load,
		  ibuffer_next_unload,
		  buffer_size
	      );
	    }

	    if(thread_tile.thread_rank() == 0){
	      for(int istep=0; istep<advance_remainder;++istep  ){
		advance_plow(
		    list_next_load,
		    list_next_unload,
		    base_gap,
		    gaps,
		    ngaps,
		    buffer,
		    ibuffer_next_load,
		    ibuffer_next_unload,
		    buffer_size
		);
	      }
	      end_convex(
		  list_next_load,
		  list_next_unload,
		  base_gap,
		  gaps,
		  ngaps,
		  buffer,
		  ibuffer_next_load,
		  ibuffer_next_unload,
		  buffer_size,
		  plow_footprint,
		  nthreads_per_chain
	      );
	    }
	  }

	}

	
      } // namespace



      int calculate_total_buffer_size_bytes(
	  const int plow_footprint,
	  const int nthreads_per_chain,
	  const int nchains_per_block
      ){
	int total_buffer_size_elements =0;
	switch(nthreads_per_chain){
	case 1:
	  {
	    constexpr int nthreads_per_chain_ = 1;
	    total_buffer_size_elements =  calculate_buffer_size_per_chain<nthreads_per_chain_>(plow_footprint);
	  }
	  break;
	case 2:
	  {
	    constexpr int nthreads_per_chain_ = 2;
	    total_buffer_size_elements =  calculate_buffer_size_per_chain<nthreads_per_chain_>(plow_footprint);
	  }
	  break;
	case 4:
	  {
	    constexpr int nthreads_per_chain_ = 4;
	    total_buffer_size_elements =  calculate_buffer_size_per_chain<nthreads_per_chain_>(plow_footprint);
	  }
	  break;
	case 8:
	  {
	    constexpr int nthreads_per_chain_ = 8;
	    total_buffer_size_elements =  calculate_buffer_size_per_chain<nthreads_per_chain_>(plow_footprint);
	  }
	  break;
	case 16:
	  {
	    constexpr int nthreads_per_chain_ = 16;
	    total_buffer_size_elements =  calculate_buffer_size_per_chain<nthreads_per_chain_>(plow_footprint);
	  }
	  break;
	case 32:
	  {
	    constexpr int nthreads_per_chain_ = 32;
	    total_buffer_size_elements =  calculate_buffer_size_per_chain<nthreads_per_chain_>(plow_footprint);
	  }
	  break;
	default:
	  throw std::exception();
	}
	return total_buffer_size_elements*nchains_per_block*sizeof(float);
      }



      int plow_footprint(
	  const int * const  relative_gaps,
	  const int nrelative_gaps,
	  const int nthreads_per_chain
      ){
	switch(nthreads_per_chain){
	case 1:
	  {
	    constexpr int nthreads_per_chain_ = 1;
	    return calculate_plow_footprint<nthreads_per_chain_>(
		relative_gaps,
		nrelative_gaps);
	  }
	  break;
	case 2:
	  {
	    constexpr int nthreads_per_chain_ = 2;
	    return calculate_plow_footprint<nthreads_per_chain_>(
		relative_gaps,
		nrelative_gaps);
	  }
	  break;
	case 4:
	  {
	    constexpr int nthreads_per_chain_ = 4;
	    return calculate_plow_footprint<nthreads_per_chain_>(
		relative_gaps,
		nrelative_gaps);
	  }
	  break;
	case 8:
	  {
	    constexpr int nthreads_per_chain_ = 8;
	    return calculate_plow_footprint<nthreads_per_chain_>(
		relative_gaps,
		nrelative_gaps);
	  }
	  break;
	case 16:
	  {
	    constexpr int nthreads_per_chain_ = 16;
	    return calculate_plow_footprint<nthreads_per_chain_>(
		relative_gaps,
		nrelative_gaps);
	  }
	  break;
	case 32:
	  {
	    constexpr int nthreads_per_chain_ = 32;
	    return calculate_plow_footprint<nthreads_per_chain_>(
		relative_gaps,
		nrelative_gaps);
	  }
	  break;

	default:
	  throw std::exception();// we arent perpared for other nthreads_per_chain
	}
      }



      void sort_plow_blocked_blocked(
	  cudaStream_t stream,
	  float* const list,
	  const int list_size,
	  const int base_gap,
	  int* const relative_gaps,
	  const int* const relative_gaps_host,
	  const int nrelative_gaps,
	  const MacroTileSeries tile_series,
	  const int chain_offset,
	  const int nchains_per_block,
	  const int nthreads_per_chain,
	  const dim3 grid
      ){
	int shared_memory=0;
	switch(nthreads_per_chain){

	case 1:
	  {
	    constexpr int nthreads = 1;
	    shared_memory=
	      calculate_total_buffer_size_bytes(
		  calculate_plow_footprint<nthreads>(
		      relative_gaps_host,
		      nrelative_gaps),
		  nthreads,
		  nchains_per_block	  
	      );
	    sort_blocked_blocked<nthreads>
	      <<<
		grid,
		  nchains_per_block*nthreads_per_chain,
		  shared_memory,
		  stream
		  >>>
	      (
		  list,
		  list_size,
		  tile_series.first_tile_start,
		  chain_offset,
		  tile_series.tile_size,
		  tile_series.tile_skip,
		  relative_gaps,
		  nrelative_gaps,
		  base_gap
	      );
	  }
	  break;
	case 2:
	  {
	    constexpr int nthreads = 2;
	    shared_memory=
	      calculate_total_buffer_size_bytes(
		  calculate_plow_footprint<nthreads>(
		      relative_gaps_host,
		      nrelative_gaps),
		  nthreads,
		  nchains_per_block
	      );
	    sort_blocked_blocked<nthreads>
	      <<<
		grid,
		  nchains_per_block*nthreads_per_chain,
		  shared_memory,
		  stream
		  >>>
	      (
		  list,
		  list_size,
		  tile_series.first_tile_start,
		  chain_offset,
		  tile_series.tile_size,
		  tile_series.tile_skip,
		  relative_gaps,
		  nrelative_gaps,
		  base_gap
	      );
	  }
	  break;
	case 4:
	  {
	    constexpr int nthreads = 4;
	    shared_memory=
	      calculate_total_buffer_size_bytes(
		  calculate_plow_footprint<nthreads>(
		      relative_gaps_host,
		      nrelative_gaps),
		  nthreads,
		  nchains_per_block
	      );
	    sort_blocked_blocked<nthreads>
	      <<<
		grid,
		  nchains_per_block*nthreads_per_chain,
		  shared_memory,
		  stream
		  >>>
	      (
		  list,
		  list_size,
		  tile_series.first_tile_start,
		  chain_offset,
		  tile_series.tile_size,
		  tile_series.tile_skip,
		  relative_gaps,
		  nrelative_gaps,
		  base_gap
	      );
	  }
	  break;
	case 8:
	  {
	    constexpr int nthreads = 8;
	    shared_memory=
	      calculate_total_buffer_size_bytes(
		  calculate_plow_footprint<nthreads>(
		      relative_gaps_host,
		      nrelative_gaps),
		  nthreads,
		  nchains_per_block
	      );
	    sort_blocked_blocked<nthreads>
	      <<<
		grid,
		  nchains_per_block*nthreads_per_chain,
		  shared_memory,
		  stream
		  >>>
	      (
		  list,
		  list_size,
		  tile_series.first_tile_start,
		  chain_offset,
		  tile_series.tile_size,
		  tile_series.tile_skip,
		  relative_gaps,
		  nrelative_gaps,
		  base_gap
	      );
	  }
	  break;
	case 16:
	  {
	    constexpr int nthreads = 16;
	    shared_memory=
	      calculate_total_buffer_size_bytes(
		  calculate_plow_footprint<nthreads>(
		      relative_gaps_host,
		      nrelative_gaps),
		  nthreads,
		  nchains_per_block
	      );
	    sort_blocked_blocked<nthreads>
	      <<<
		grid,
		  nchains_per_block*nthreads_per_chain,
		  shared_memory,
		  stream
		  >>>
	      (
		  list,
		  list_size,
		  tile_series.first_tile_start,
		  chain_offset,
		  tile_series.tile_size,
		  tile_series.tile_skip,
		  relative_gaps,
		  nrelative_gaps,
		  base_gap
	      );
	  }
	  break;
	case 32:
	  {
	    constexpr int nthreads = 32;
	    shared_memory=
	      calculate_total_buffer_size_bytes(
		  calculate_plow_footprint<nthreads>(
		      relative_gaps_host,
		      nrelative_gaps),
		  nthreads,
		  nchains_per_block
	      );
	    sort_blocked_blocked<nthreads>
	      <<<
		grid,
		  nchains_per_block*nthreads_per_chain,
		  shared_memory,
		  stream
		  >>>
	      (
		  list,
		  list_size,
		  tile_series.first_tile_start,
		  chain_offset,
		  tile_series.tile_size,
		  tile_series.tile_skip,
		  relative_gaps,
		  nrelative_gaps,
		  base_gap
	      );
	  }
	  break;
	default:
	  throw std::exception();
	}	
      }
    

    
      void sort_plow_convex_convex(
	  cudaStream_t stream,
	  float* const list,
	  const int list_size,
	  const int base_gap,
	  int* const relative_gaps,
	  const int* const relative_gaps_host,
	  const int nrelative_gaps,
	  const MacroTileSeries tile_series,
	  const int chain_offset,
	  const int nchains_per_block,
	  const int nthreads_per_chain,
	  const dim3 grid
      ){
	int shared_memory=0;
	switch(nthreads_per_chain){

	case 1:
	  {
	    constexpr int nthreads = 1;
	    shared_memory=
	      calculate_total_buffer_size_bytes(
		  calculate_plow_footprint<nthreads>(
		      relative_gaps_host,
		      nrelative_gaps),
		  nthreads,
		  nchains_per_block
	      );
	    sort_convex_convex<nthreads>
	      <<<
		grid,
		  nchains_per_block*nthreads_per_chain,
		  shared_memory,
		  stream
		  >>>
	      (
		  list,
		  list_size,
		  tile_series.first_tile_start,
		  chain_offset,
		  tile_series.tile_size,
		  tile_series.tile_skip,
		  relative_gaps,
		  nrelative_gaps,
		  base_gap
	      );
	  }
	  break;
	case 2:
	  {
	    constexpr int nthreads = 2;
	    shared_memory=
	      calculate_total_buffer_size_bytes(
		  calculate_plow_footprint<nthreads>(
		      relative_gaps_host,
		      nrelative_gaps),
		  nthreads,
		  nchains_per_block
	      );
	    sort_convex_convex<nthreads>
	      <<<
		grid,
		  nchains_per_block*nthreads_per_chain,
		  shared_memory,
		  stream
		  >>>
	      (
		  list,
		  list_size,
		  tile_series.first_tile_start,
		  chain_offset,
		  tile_series.tile_size,
		  tile_series.tile_skip,
		  relative_gaps,
		  nrelative_gaps,
		  base_gap
	      );
	  }
	  break;
	case 4:
	  {
	    constexpr int nthreads = 4;
	    shared_memory=
	      calculate_total_buffer_size_bytes(
		  calculate_plow_footprint<nthreads>(
		      relative_gaps_host,
		      nrelative_gaps),
		  nthreads,
		  nchains_per_block
	      );
	    sort_convex_convex<nthreads>
	      <<<
		grid,
		  nchains_per_block*nthreads_per_chain,
		  shared_memory,
		  stream
		  >>>
	      (
		  list,
		  list_size,
		  tile_series.first_tile_start,
		  chain_offset,
		  tile_series.tile_size,
		  tile_series.tile_skip,
		  relative_gaps,
		  nrelative_gaps,
		  base_gap
	      );
	  }
	  break;
	case 8:
	  {
	    constexpr int nthreads = 8;
	    shared_memory=
	      calculate_total_buffer_size_bytes(
		  calculate_plow_footprint<nthreads>(
		      relative_gaps_host,
		      nrelative_gaps),
		  nthreads,
		  nchains_per_block
	      );
	    sort_convex_convex<nthreads>
	      <<<
		grid,
		  nchains_per_block*nthreads_per_chain,
		  shared_memory,
		  stream
		  >>>
	      (
		  list,
		  list_size,
		  tile_series.first_tile_start,
		  chain_offset,
		  tile_series.tile_size,
		  tile_series.tile_skip,
		  relative_gaps,
		  nrelative_gaps,
		  base_gap
	      );
	  }
	  break;
	case 16:
	  {
	    constexpr int nthreads = 16;
	    shared_memory=
	      calculate_total_buffer_size_bytes(
		  calculate_plow_footprint<nthreads>(
		      relative_gaps_host,
		      nrelative_gaps),
		  nthreads,
		  nchains_per_block
	      );
	    sort_convex_convex<nthreads>
	      <<<
		grid,
		  nchains_per_block*nthreads_per_chain,
		  shared_memory,
		  stream
		  >>>
	      (
		  list,
		  list_size,
		  tile_series.first_tile_start,
		  chain_offset,
		  tile_series.tile_size,
		  tile_series.tile_skip,
		  relative_gaps,
		  nrelative_gaps,
		  base_gap
	      );
	  }
	  break;
	case 32:
	  {
	    constexpr int nthreads = 32;
	    shared_memory=
	      calculate_total_buffer_size_bytes(
		  calculate_plow_footprint<nthreads>(
		      relative_gaps_host,
		      nrelative_gaps),
		  nthreads,
		  nchains_per_block
	      );
	    sort_convex_convex<nthreads>
	      <<<
		grid,
		  nchains_per_block*nthreads_per_chain,
		  shared_memory,
		  stream
		  >>>
	      (
		  list,
		  list_size,
		  tile_series.first_tile_start,
		  chain_offset,
		  tile_series.tile_size,
		  tile_series.tile_skip,
		  relative_gaps,
		  nrelative_gaps,
		  base_gap
	      );
	  }
	  break;
	default:
	  throw std::exception();
	}	      
      }

    }  // namespace unbuffered_gaps
    
    
  } // namespace internal
} // namespace prattsort
