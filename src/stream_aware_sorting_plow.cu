#include <cooperative_groups.h>


#include "prattsort/stream_aware_sorter_implementation.hpp"
#include "private/device_functions.cuh"

namespace prattsort{
  namespace optsort{
    namespace stream_aware{
      namespace on_device{

	namespace plow{
	  
	  /** @brief subtracts some amount from an index into the buffer
	   *
	   * the subtrahend must be smaller than buffer_size
	   */
	  __device__ int sub_from_index(
	      int index,       // the index
	      int sub,         // subtrahend, must be smaller than buffer_size
	      int buffer_size  // the size of the buffer
	  ){
	    const int i = index-sub;
	    return i<0? i+buffer_size: i;
	  }



	  /** @brief adds some amount to an index into the rotating buffer.
	   *
	   * the summand must be smaller (or equal) to the buffer size.
	   */
	  __device__ int add_to_index(
	      int index,
	      int add,
	      int buffer_size
	  ){
	    const int i = index+add;
	    return i>=buffer_size? i-buffer_size: i; 
	  }



	  /** @brief calculate size of a buffer for a single chain.
	   *
	   */
	  __device__ __host__ float calculate_buffer_size(int plow_footprint){
	    // for the simple case the buffer size is the plow_footprint
	    // "rounded" to the next larger multiple of 32 +1 to avoid bank conflicts 
	    return ((plow_footprint -1+32-1)/32)*32+1;
	  }


	  namespace simple_configuration{

	    /** @brief load a single element from the list intothe buffer 
	     *
	     * loads an element and updates list_next_load and ibuffer_next_load
	     */
	    __device__ void load_element(
		float *& list_next_load,
		int base_gap,
		float *  buffer,
		int& ibuffer_next_load,
		int  buffer_size
	    ){
	      *(buffer + ibuffer_next_load) = *list_next_load;
	      list_next_load  = list_next_load+base_gap;
	      ibuffer_next_load = add_to_index(ibuffer_next_load,1, buffer_size);
	    }



	    /** @brief store a single element to the list into the buffer.
	     *
	     * stores an element and updates 
	     */
	    void __device__ store_element(
		float *& list_next_unload,
	        int base_gap,
		float *  buffer,
		int& ibuffer_next_unload,
	        int buffer_size
	    ){
	      *list_next_unload = *(buffer + ibuffer_next_unload) ;
	      list_next_unload  = list_next_unload+base_gap;
	      ibuffer_next_unload = add_to_index(ibuffer_next_unload,1, buffer_size);
	    }



	    /** @brief  execute the gaps in a plow.
	     *
	     * can also be used for a partial plow.
	     */
	    void __device__ execute_plow(
		float * buffer,
	        int ilast_offset, // one after the upper offset of the first  gap to be executed
		int buffer_size,
		const int * gaps,
	        int ngaps
	    ){
	      
	      int upper_offset = sub_from_index(ilast_offset,1,buffer_size) ;
	      for(int igap=ngaps-1; igap >=0; --igap){
		const int lower_offset = sub_from_index(upper_offset,gaps[igap],buffer_size);
		compare_exchange_kernel(buffer+lower_offset, buffer+upper_offset);
		upper_offset = lower_offset;
	      }
	    }



	    /** @brief calculates the size of the plow in the shared buffer.
	     *
	     * closely related to execute plow.
	     */
	    __device__ __host__ float calculate_plow_footprint(
		const int* gaps,
		int ngaps
	    ){
	      //for this configuration the plow footprint is simply the sum of gaps +1  
	      int footprint = 1;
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
		int const * const gaps, // we assume that gaps are ordered first to base_gap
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



	    /** @brief wind up of a left blocked macro tile.
	     *
	     */
	    void __device__ start_blocked(
		float*& list_next_load,
		float*& list_next_unload,
		int base_gap,
		const int * gaps,
		int ngaps,
		float * buffer,
		int& ibuffer_next_load,
		int& ibuffer_next_unload,
		int buffer_size
	    ){
	      assert(ngaps>0);
	      for(int imin_gap=ngaps-1; imin_gap >= 0; --imin_gap){
		for(int i=0; i<gaps[imin_gap]; i++){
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
		int base_gap,
		int * gaps, // we assume that gaps are ordered first to base_gap
		int   ngaps,
		float * buffer,
		int & ibuffer_next_load,
		int & ibuffer_next_unload,
		int buffer_size,
		int plow_length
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



	    void __device__ start_convex(
		float *& list_next_load,
		float *& list_next_unload,
		int base_gap,
		const int * gaps, 
		int   ngaps,
		float * buffer,
		int& ibuffer_next_load,
		int& ibuffer_next_unload,
		int buffer_size
	    ){
	      if(ngaps>0){
		for(int imin_gap=ngaps-1; imin_gap >= 0; --imin_gap){
		  for(int i=0; i<gaps[imin_gap]; i++){
		    load_element(list_next_load, base_gap, buffer, ibuffer_next_load, buffer_size);
		    execute_plow( buffer, ibuffer_next_load, buffer_size, gaps+(imin_gap+1), ngaps-(imin_gap+1));	   
		  }
		  for(int i=0; i<gaps[imin_gap]; i++){
		    load_element(list_next_load, base_gap, buffer, ibuffer_next_load, buffer_size);
		    execute_plow( buffer, ibuffer_next_load, buffer_size, gaps+imin_gap, ngaps-imin_gap);

		    store_element(list_next_unload, base_gap, buffer, ibuffer_next_unload, buffer_size);
	   
		  }
		}
	      }
	    }



	    void __device__ end_convex(
		float *& list_next_load,
		float *& list_next_unload,
		int base_gap,
		const int * gaps, // we assume that gaps are ordered first to base_gap
		int   ngaps,
		float * buffer,
		int & ibuffer_next_load,
		int & ibuffer_next_unload,
		int buffer_size,
		int plow_footprint
	    ){
	      for(int i=0; i<plow_footprint-1; i++){
		store_element(list_next_unload,
			      base_gap,
			      buffer,
			      ibuffer_next_unload,
			      buffer_size);
	      }
	    }



	    /** @brief execute a plow for some macro tiles. 
	     *
	     * each row of blocks handles another macro tile.
	     *   each colum handles another chain.
	     */
	    void __global__ sort_blocked_blocked(
		float* list,          /// pointer to the list 
		int list_size,        /// length of the list
		int first_tile_start, /// where the first tile starts
		int chain_offset,     /// do not handle chain_offset chains.
		int tile_size,        /// size of a tile
		int tile_skip,        /// distance between the start of a one tile to the next 
		int* gaps,            /// pointer to the list of gaps
		int ngaps,            /// number of gaps
		int base_gap          /// base gap.
	    ){
	      // memory reserved for all buffers for all chains.
	      // must be blockDim.x*buffer_size
	      extern __shared__ float buffers []; 

  
	      
	      const int plow_footprint = calculate_plow_footprint(gaps, ngaps);
	      const int buffer_size = calculate_buffer_size(plow_footprint);
	      // buffer of the current thread. The thread has a buffer of size
	      // buffer_size reserved.
	      float * const buffer =buffers+ buffer_size *threadIdx.x;
	      
	      // start of the current macro tile
	      const int current_tile_start = first_tile_start+tile_skip*blockIdx.y;
	      // index of the chain this thread handles
	      //   the chain is identified by the offset of the first element from the start of the tile.
	      const int ichain = chain_offset+blockIdx.x*blockDim.x+threadIdx.x;

	      const int chain_start = current_tile_start +ichain;
	      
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

		int nadvance_limit = nelements_to_load - plow_footprint+1;
		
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
		for (int istep=0; istep < nadvance_limit  ; istep++){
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



	    /** @brief execute a plow for some macro tiles. 
	     *
	     * each row of blocks handles another macro tile.
	     *   each thread handles another chain.
	     *  note that convex borders require access to elements outside the tile.
	     */
	    void __global__ sort_convex_convex(
		float* list,          /// pointer to the list 
		int list_size,        /// length of the list
		int first_tile_start, /// where the first tile starts 
		int chain_offset,     /// do not handle chain_offset chains.
		int tile_size,        /// size of a tile
		int tile_skip,        /// distance between the start of a one tile to the next 
		int* gaps,            /// pointer to the list of gaps
		int ngaps,            /// number of gaps
		int base_gap          /// base gap.
	    ){
	      // memory reserved for all buffers for all chains.
	      // must be blockDim.x*buffer_size
	      extern __shared__ float buffers []; 

  
	      
	      const int plow_footprint = calculate_plow_footprint(gaps, ngaps);
	      const int buffer_size = calculate_buffer_size(plow_footprint);
	      // buffer of the current chain. The thread has a buffer of size
	      // buffer_size reserved.
	      float * const buffer =buffers+ buffer_size *threadIdx.x;
	      
	      const int current_tile_start = first_tile_start+tile_skip*blockIdx.y;
	      // index of the chain this thread handles
	      //   the chain is identified by the offset of the first element from the start of the tile.
	      const int ichain = chain_offset+blockIdx.x*blockDim.x+threadIdx.x;

	      // the first element this convex startup accesses
	      const int convex_start = current_tile_start + ichain - base_gap*(plow_footprint-1);
	      
	      // end of the macro_tile.
	      // either start + tile size or list_size (as index) whatever is smaller.
	      const int macro_tile_end = (current_tile_start+tile_size) < list_size
		?(current_tile_start+tile_size)
		: list_size;

	      // number of element in the current chain strictly in the current macro tile
	      const int nelements_in_macro_tile = ((macro_tile_end - current_tile_start+base_gap-1)/base_gap);
	     
	      
	      if (ichain <base_gap){
		// we use a rotating buffer therefore we need to map the indices into [0,buffer_size)
		// and can't directly use pointer.
		int ibuffer_next_load = 0    ; // position in the buffer to which we load the next element.
		int ibuffer_next_unload = 0  ; // position in the buffer from which we unload the next element. (of cours only after a preceding load).
		
		float* list_next_load = list + convex_start; // position in memory to load the next float from.
		float* list_next_unload = list_next_load; // position in memory to store the next unload to.

		//		int nadvance_limit = nelements_to_load - plow_footprint+1;
		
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
		// the logic is, each advance unloads one element, the first is the first in the macro tile.
		for (int istep=0; istep < nelements_in_macro_tile  ; istep++){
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
		    plow_footprint
		);
	      }

	    }

	    
	  }
	}
      }



      void sort_plow_blocked_blocked_simple_configuration(
	  cudaStream_t stream,
	  float* list,
	  int list_size,
	  int base_gap,
	  int* relative_gaps,
	  const int* relative_gaps_host,
	  int nrelative_gaps,
	  MacroTileSeries tile_series,
	  int chain_offset,
	  int nchains_per_block,
	  dim3 grid
      ){
	using namespace stream_aware::on_device::plow;
	int shared_memory = calculate_buffer_size(simple_configuration::calculate_plow_footprint(relative_gaps_host, nrelative_gaps))*nchains_per_block*sizeof(float);
	simple_configuration::sort_blocked_blocked
	  <<<
	    grid,
	      nchains_per_block,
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
      
    

    
      void sort_plow_convex_convex_simple_configuration(
	  cudaStream_t stream,
	  float* list,
	  int list_size,
	  int base_gap,
	  int* relative_gaps,
	  const int* relative_gaps_host,
	  int nrelative_gaps,
	  MacroTileSeries tile_series,
	  int chain_offset,
	  int nchains_per_block,
	  dim3 grid
      ){
	using namespace stream_aware::on_device::plow;
	int shared_memory = calculate_buffer_size(simple_configuration::calculate_plow_footprint(relative_gaps_host, nrelative_gaps))*nchains_per_block*sizeof(float);
	simple_configuration::sort_convex_convex
	  <<<
	    grid,
	      nchains_per_block,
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

    }
  }
}
