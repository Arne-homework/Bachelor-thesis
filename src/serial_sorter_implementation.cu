#include <stdio.h>


#include <iostream>
#include <vector>
#include <array>
#include <cassert>

#include "prattsort/serial_sorter_implementation.hpp"

namespace prattsort{
  namespace optsort{

    //// compare and exchange on the device
    void __device__ device_compare_exchange_kernel(float* lower, float* higher){
      if(*lower > *higher ){
	float tmp = *lower ;
	*lower = *higher   ;
	*higher = tmp      ;
      }
    }



    //// sort an extracted subsequence by a specific gap
    void __device__ device_sort_extracted_subsequence_by_gap(float* list,
							     int gap,
							     int nelements_in_sequence,
							     int nmax_elements_in_sequence){
      for(int ice = 0; ice < nmax_elements_in_sequence-gap; ice++ ){
	if (ice+gap <nelements_in_sequence){
	  device_compare_exchange_kernel(list+ice, list+ice+gap);
	}
      }
    }



    //// sort an extracted subsequence
    void __global__ sort_extracted_subsequence(float* list,
					       int list_size,
					       int*gaps,
					       int ngaps,
					       int nsequences){
      int threadid = threadIdx.x + blockDim.x*blockIdx.x; // the id of the current
      int in_block_id =threadIdx.x ;
      // int block_size =  blockDim.x ; // the number of threads in a block
      // we use shared memory as a manually managed buffer
      extern __shared__ float buffer[];
      if(threadid < nsequences){
	int nmax_elements_in_sequence = (list_size+nsequences-1)/nsequences; // maximum number of elements any thread can have in the sequence
	// each thread has a dedicated area in the buffer.
	// the start of each area is at a multiple of 33 (number of banks+1)
	// to avoid bank conflicts
	int in_buffer_offset = (((nmax_elements_in_sequence +32-1)/32)*32+1)*in_block_id;
	int nelements_in_sequence = 0;
	//load the elements into buffer
	for (int i =0 ; i< nmax_elements_in_sequence; i++){
	  int src = i*nsequences+threadid;
	  if(src <  list_size){
	    nelements_in_sequence ++;
	    int dst = in_buffer_offset + i;
	    float tmp = list[src];
	    buffer[dst] = tmp; // copy element from memory into shared memory	  
	  }
	}

	for (int i=0; i < ngaps; i++){
	  device_sort_extracted_subsequence_by_gap(buffer+in_buffer_offset,
						   gaps[i],
						   nelements_in_sequence,
						   nmax_elements_in_sequence);
	} 
      
	for (int i =0 ; i< nmax_elements_in_sequence; i++){
	  int dst = i*nsequences+threadid;
	  if(dst <  list_size){
	    int src = in_buffer_offset + i;
	    list[dst] = buffer[src]; // copy element from shared memory intoglobal memory	  
	  }
	}
      }
    }


  
    __device__ __host__ int calculate_plow_footprint(int*gaps, int ngaps ){
     
      int total = 0;
      for (int igap=0; igap < ngaps; igap++){
	total += gaps[igap];
      }
      return total;
    }


    
    __device__ __host__ int calculate_plow_section_size(int*gaps, int ngaps){
      // as advancement starts with loading another element ,
      //the minimum section size is one greater than the plow_footprint
      int minimum_section_size = calculate_plow_footprint(gaps, ngaps) + 1;

      // threads usually access the same index within their respective section at the same time.
      // however the shared memory consists of 32 banks,
      // threads should not access the same bank at the same time.
      // so we ensure that each section size is one larger than a multiple of 32.
      // since we add one element, we only need round up the minimum section size -1.
      int buffer_section_size = ((minimum_section_size-1 + 32 - 1)/32)*32 +1;
      return buffer_section_size;
    }


    
    void __device__ load_element(float ** list_next_load,
				 int base_gap,
				 float * buffer,
				 int* isection_next_load,
				 int section_length){
      *(buffer + *isection_next_load) = **list_next_load;
      *list_next_load  = *list_next_load+base_gap;
      *isection_next_load = (*isection_next_load+1)% section_length;
    }


  
    void __device__ store_element(float ** list_next_unload,
				  int base_gap,
				  float * buffer,
				  int* isection_next_unload,
				  int section_length){
      **list_next_unload = *(buffer + *isection_next_unload) ;
      *list_next_unload  = *list_next_unload+base_gap;
      *isection_next_unload = (*isection_next_unload+1)% section_length;
    }


  
    void __device__ multiple_ce(float * buffer,
				int* isection_next_load,
				int section_length,
				int* gaps,
				int ngaps
				){
      int upper_offset = (*isection_next_load+section_length-1)%section_length;
      for(int igap=0; igap < ngaps; igap++){
	int lower_offset = (upper_offset+section_length-gaps[igap])%section_length;
	device_compare_exchange_kernel(buffer+lower_offset, buffer+upper_offset);
	upper_offset = lower_offset;
      }
    }



    void __device__ advance_plow(float ** list_next_load,
				 float ** list_next_unload,
				 int base_gap,
				 int * gaps, // we assume that gaps are ordered first to base_gap
				 int   ngaps,
				 float * buffer,
				 int * isection_next_load,
				 int * isection_next_unload,
				 int section_length){
      load_element(list_next_load, base_gap, buffer, isection_next_load, section_length);
      multiple_ce(buffer, isection_next_load,section_length, gaps, ngaps);
      store_element(list_next_unload, base_gap, buffer, isection_next_unload, section_length);
    }



    void __device__ start_convex(float ** list_next_load,
				 float ** list_next_unload,
				 int base_gap,
				 int * gaps, // we assume that gaps are ordered first to base_gap
				 int   ngaps,
				 float * buffer,
				 int * isection_next_load,
				 int * isection_next_unload,
				 int section_length){
      if(ngaps>0){
	for(int imax_gap=0; imax_gap<ngaps; imax_gap++){
	  for(int i=0; i<gaps[imax_gap]; i++){
	    load_element(list_next_load, base_gap, buffer, isection_next_load, section_length);
	    multiple_ce( buffer, isection_next_load, section_length, gaps, imax_gap);	   
	  }
	  for(int i=0; i<gaps[imax_gap]; i++){
	    load_element(list_next_load, base_gap, buffer, isection_next_load, section_length);
	    multiple_ce( buffer, isection_next_load, section_length, gaps, imax_gap+1);

	    store_element(list_next_unload, base_gap, buffer, isection_next_unload, section_length);
	   
	  }
	}
      }
    }



    void __device__ end_convex(float ** list_next_load,
			       float ** list_next_unload,
			       int base_gap,
			       int * gaps, // we assume that gaps are ordered first to base_gap
			       int   ngaps,
			       float * buffer,
			       int * isection_next_load,
			       int * isection_next_unload,
			       int section_length,
			       int plow_length){
      for(int i=0; i<plow_length; i++){
	store_element(list_next_unload,
		      base_gap,
		      buffer,
		      isection_next_unload,
		      section_length);
      }
    }


    
    void __device__ start_blocked(float ** list_next_load,
				  float ** list_next_unload,
				  int base_gap,
				  int * gaps, // we assume that gaps are ordered first to base_gap
				  int   ngaps,
				  float * buffer,
				  int * isection_next_load,
				  int * isection_next_unload,
				  int section_length){
      if(ngaps>0){
	for(int imax_gap=0; imax_gap<ngaps; imax_gap++){
	  for(int i=0; i<gaps[imax_gap]; i++){
	    load_element(list_next_load, base_gap, buffer, isection_next_load, section_length);
	    multiple_ce( buffer, isection_next_load, section_length, gaps, imax_gap);	   
	  }
	}
      }
    }



    void __device__ end_blocked(float ** list_next_load,
			       float ** list_next_unload,
			       int base_gap,
			       int * gaps, // we assume that gaps are ordered first to base_gap
			       int   ngaps,
			       float * buffer,
			       int * isection_next_load,
			       int * isection_next_unload,
			       int section_length,
			       int plow_length){
      int plow_end= isection_next_load[0];
      for(int imin_gap=0; imin_gap<ngaps; imin_gap++){
	plow_end -= gaps[imin_gap];
	for(int i=0; i<gaps[imin_gap]; i++){
	  plow_end +=1;
	  multiple_ce( buffer, &plow_end, section_length, gaps+(imin_gap+1), ngaps-(imin_gap+1));	   
	  store_element(list_next_unload,
			base_gap,
			buffer,
			isection_next_unload,
			section_length);
	}
      }
    }



    void __global__ sort_large_plow_blocked_blocked(float* list,
						  int* macro_tile_start_offsets, // offset of the start of the macro_tile in list
						  // convex algorithms access the list well outside the start of the macro tile.
						  int* macro_tile_end_offsets,
						  int  base_gap,
						  int* gaps,
						  int  ngaps
						  ){
    
      extern __shared__ float buffer [];

      int imacro_tile = blockIdx.y; //index of the macro_tile this thread block is assigned to. 
      int ithread = threadIdx.x + blockDim.x*blockIdx.x; // index of the thread in the micro tile
      int ithread_in_block = threadIdx.x; // index of the thread in the block.
      int start_offset = macro_tile_start_offsets[imacro_tile]+ithread; // start offset of the macro_tile 
      int macro_tile_length_micro_tiles = ((macro_tile_end_offsets[imacro_tile]
					    - start_offset)
					   + base_gap -1)/base_gap;
      if(ithread<base_gap){
	int plow_footprint = calculate_plow_footprint(gaps,ngaps); // footprint of the plow in cache.

	// as the plow is advanced by first loading a new element,
	// the needed size in buffer is one larger than the plow footprint
	//int required_section_size = plow_footprint + 1;
	int buffer_section_size = calculate_plow_section_size(gaps, ngaps);
	//((required_section_size-1 + 32 - 1)/32)*32 +1; // the buffer is split into section (1 section per thread)
	// to avoid bank conflicts we make sure we round up to the next multiple of the number of banks (32)
	// and then add 1
	float* section_base     =  buffer+ buffer_section_size*ithread_in_block;
	int ibuffer_next_unload = 0;
	int ibuffer_next_load   = 0;
 
	float* list_next_unload = list + start_offset;
	float* list_next_load = list_next_unload;
      
	start_blocked(&list_next_load,
		      &list_next_unload,
		      base_gap,
		      gaps,
		      ngaps,
		      section_base,
		      &ibuffer_next_load,
		      &ibuffer_next_unload,
		      buffer_section_size);
	for (int istep=0; istep < macro_tile_length_micro_tiles-plow_footprint ; istep++){
	  advance_plow(&list_next_load,
		       &list_next_unload,
		       base_gap,
		       gaps,
		       ngaps,
		       section_base,
		       &ibuffer_next_load,
		       &ibuffer_next_unload,
		       buffer_section_size);
	}
	end_blocked(&list_next_load,
		    &list_next_unload,
		    base_gap,
		    gaps,
		    ngaps,
		    section_base,
		    &ibuffer_next_load,
		    &ibuffer_next_unload,
		    buffer_section_size,
		    plow_footprint);
      }
    }
      
						    
    void __global__ sort_large_plow_convex_convex(float* list,
						  int* macro_tile_start_offsets, // offset of the start of the macro_tile in list
						  // convex algorithms access the list well outside the start of the macro tile.
						  int macro_tile_length_micro_tiles,			  // for convex convex all macro tiles need to have the same length
						  int  base_gap,
						  int* gaps,
						  int  ngaps
						  ){
    
      extern __shared__ float buffer [];
      //    int  min_buffer_per_thread = calculate_require_buffer_size_for_plow(gaps, ngaps);
      int imacro_tile = blockIdx.y; //index of the macro_tile this thread block is assigned to. 
      int ithread = threadIdx.x + blockDim.x*blockIdx.x; // index of the thread in the micro tile
      int ithread_in_block = threadIdx.x; // index of the thread in the block.
      int start_offset = macro_tile_start_offsets[imacro_tile]+ithread; // start offset of the macro_tile 

      //    int end_offset = macro_tile_end_offsets[imacro_tile];// end offset of the macro_tile 
    
      if(ithread<base_gap){
	int plow_footprint = calculate_plow_footprint(gaps,ngaps); // footprint of the plow in cache.

	// as the plow is advanced by first loading a new element,
	// the needed size in buffer is one larger than the plow footprint
	int required_section_size = plow_footprint+1;
	int buffer_section_size = ((required_section_size + 32 - 1)/32)*32 +1; // the buffer is split into section (1 section per thread)
	// to avoid bank conflicts we make sure we round up to the next multiple of the number of banks (32)
	// and then add 1
	float* section_base     =  buffer+ buffer_section_size*ithread_in_block;
	int ibuffer_next_unload = 0;
	int ibuffer_next_load   = 0;
 
	float* list_next_load = (list
				   +start_offset
				   -(plow_footprint)*base_gap
				   ); 
	float* list_next_unload = list_next_load;
      
	start_convex(&list_next_load,
		     &list_next_unload,
		     base_gap,
		     gaps,
		     ngaps,
		     section_base,
		     &ibuffer_next_load,
		     &ibuffer_next_unload,
		     buffer_section_size);
	for (int istep=0; istep < macro_tile_length_micro_tiles ; istep++){
	  advance_plow(&list_next_load,
		       &list_next_unload,
		       base_gap,
		       gaps,
		       ngaps,
		       section_base,
		       &ibuffer_next_load,
		       &ibuffer_next_unload,
		       buffer_section_size);
	}
	end_convex(&list_next_load,
		   &list_next_unload,
		   base_gap,
		   gaps,
		   ngaps,
		   section_base,
		   &ibuffer_next_load,
		   &ibuffer_next_unload,
		   buffer_section_size,
		   plow_footprint);


      
      }
    }


    
    int SerialSorterImplementation::calculate_shared_memory_per_thread(std::vector<int>& gaps){
      return optsort::calculate_plow_section_size(gaps.data(), static_cast<int>(gaps.size()))*4;
    }


    
    SerialSorterImplementation SerialSorterImplementation::create(const std::vector<float>& list){
      auto device_list_uptr = prattsort::optsort::allocate_device_memory<float>(list.size());
      cudaError_t err =cudaSuccess;
      err = cudaMemcpy(device_list_uptr.get(), list.data(), list.size()*sizeof(float), cudaMemcpyHostToDevice);

      if(err!=cudaSuccess){
	throw bad_cuda_copy();
      }
      return SerialSorterImplementation(std::move(device_list_uptr), list.size() );
    }


    void SerialSorterImplementation::extract_result(std::vector<float>& list){
      cudaError_t err = cudaMemcpy(list.data(),
				   this->list_uptr_.get(),
				   list.size()*sizeof(float),
				   cudaMemcpyDeviceToHost);
      if (err != cudaSuccess) {
	throw bad_cuda_copy();
      }

    };

    

    void SerialSorterImplementation::sort_large_plow_convex_convex(int base_gap,
								   std::vector<int>& gaps,
								   std::vector<int>& macro_tile_starts,
								   int macro_tile_length,
								   int nthreads_per_block,
								   int ignored
								   ){
      assert(macro_tile_length % base_gap == 0);
      int shared_memory = nthreads_per_block * this->calculate_shared_memory_per_thread(gaps);
      dim3 nblocks ((base_gap+nthreads_per_block-1)/nthreads_per_block, macro_tile_starts.size());
      auto device_macro_tile_start_offsets_uptr = optsort::allocate_device_memory<int>(macro_tile_starts.size());
      int macro_tile_length_micro_tiles = macro_tile_length / base_gap;
      auto device_gap_list_uptr = optsort::allocate_device_memory<int>(gaps.size());
      cudaError_t err;
      
      err = cudaMemcpy(device_gap_list_uptr.get(), gaps.data(), gaps.size()*sizeof(int), cudaMemcpyHostToDevice);

      if (err != cudaSuccess) {
	throw bad_cuda_copy();
      }
      err = cudaMemcpy(device_macro_tile_start_offsets_uptr.get(), macro_tile_starts.data(), macro_tile_starts.size()*sizeof(int), cudaMemcpyHostToDevice);

      if (err != cudaSuccess) {
	throw bad_cuda_copy();
      }
   
      optsort::sort_large_plow_convex_convex<<<nblocks,
	nthreads_per_block,
	shared_memory
	>>>(this->list_uptr_.get(),
	    device_macro_tile_start_offsets_uptr.get(),
	    macro_tile_length_micro_tiles,
	    base_gap,
	    device_gap_list_uptr.get(),
	    gaps.size()
	    );

      err = cudaPeekAtLastError();
      if(err != cudaSuccess){
	throw bad_cuda_kernel_launch();
      }
    }



    void SerialSorterImplementation::sort_large_plow_blocked_blocked(int base_gap,
								     std::vector<int>& gaps,
								     std::vector<int>& macro_tile_starts,
								     std::vector<int>& macro_tile_ends,
						
								     int nthreads_per_block,
								     int ignored
								     ){
      int nblocks_per_micro_tile =(base_gap+nthreads_per_block-1)/nthreads_per_block;
      int shared_memory = nthreads_per_block * this->calculate_shared_memory_per_thread(gaps);
      dim3 nblocks( nblocks_per_micro_tile, macro_tile_starts.size());
      auto device_macro_tile_start_offsets_uptr = optsort::allocate_device_memory<int>(macro_tile_starts.size());
      auto device_macro_tile_end_offsets_uptr = optsort::allocate_device_memory<int>(macro_tile_ends.size());
      auto device_gap_list_uptr = optsort::allocate_device_memory<int>(gaps.size());
      cudaError_t err;
      err = cudaMemcpy(device_gap_list_uptr.get(), gaps.data(), gaps.size()*sizeof(int), cudaMemcpyHostToDevice);

      if (err != cudaSuccess) {
	throw bad_cuda_copy();
      }
      err = cudaMemcpy(device_macro_tile_start_offsets_uptr.get(), macro_tile_starts.data(), macro_tile_starts.size()*sizeof(int), cudaMemcpyHostToDevice);

      if (err != cudaSuccess) {
	throw bad_cuda_copy();
      }
      err = cudaMemcpy(device_macro_tile_end_offsets_uptr.get(), macro_tile_ends.data(), macro_tile_ends.size()*sizeof(int), cudaMemcpyHostToDevice);

      if (err != cudaSuccess) {
	throw bad_cuda_copy();
      }
   
      optsort::sort_large_plow_blocked_blocked<<<nblocks,
	nthreads_per_block,
	shared_memory
	>>>(this->list_uptr_.get(),
	    device_macro_tile_start_offsets_uptr.get(),
	    device_macro_tile_end_offsets_uptr.get(),
	    base_gap,
	    device_gap_list_uptr.get(),
	    gaps.size()
	    );
      err = cudaPeekAtLastError();
      if(err != cudaSuccess){
	throw bad_cuda_kernel_launch();
      }

    }


  
    void SerialSorterImplementation::sort_extracted_subsequence(
						       int base_gap,
						       std::vector<int>& gaps,
						       int nthreads_per_block,
						       int shared_memory){
      auto device_gap_list_uptr = optsort::allocate_device_memory<int>(gaps.size());
      int nblocks = (base_gap+nthreads_per_block-1)/nthreads_per_block;
      cudaError_t err = cudaMemcpy(device_gap_list_uptr.get(), gaps.data(), gaps.size()*sizeof(int), cudaMemcpyHostToDevice);

      if (err != cudaSuccess) {
	throw bad_cuda_copy();
      }

      optsort::sort_extracted_subsequence<<<nblocks,
	nthreads_per_block,
	shared_memory
	>>>(this->list_uptr_.get(),
	    this->list_size_,
	    device_gap_list_uptr.get(),
	    gaps.size(),
	    base_gap);
      err = cudaPeekAtLastError();
      if(err != cudaSuccess){
	throw bad_cuda_kernel_launch();
      }

    }


  }  
}
    
