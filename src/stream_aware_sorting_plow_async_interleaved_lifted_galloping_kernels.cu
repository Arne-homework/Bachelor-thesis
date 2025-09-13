#include <cooperative_groups.h>
#include <cooperative_groups/memcpy_async.h>
#include <stdio.h>
#include <array>
#include <algorithm>

#include "prattsort/stream_aware_sorter_implementation.hpp"
#include "private/device_functions.cuh"


// a little macro to wrap print statements for debugging.
#define LOG0( stmt) if(blockIdx.x==0 and blockIdx.y==0 and threadIdx.x==0){ \
    stmt;								\
  }

namespace prattsort{
  namespace internal{

    namespace async_interleaved_lifted_galloping_kernels{
      namespace {
	namespace cg = cooperative_groups;



	template <int thread_block_tile_size>
	using thread_tile_T = cg::template thread_block_tile<thread_block_tile_size , cg::thread_block> ;


	/** @brief compares a gap sequence to an array of gaps
	 *
	 */
	template<unsigned long ngaps_>
	__host__ bool compare_gap_sequence(
	    const int ngaps,
	    const int* const gaps,
	    std::array<int,ngaps_> reference_gaps){
	  if (ngaps!=ngaps_){
	    return false;
	  }
	  return std::equal(gaps,gaps+ngaps, reference_gaps.begin());
	}



	/** @brief
	 *
	 */
	class CompareExchanger{
	private:
	  float* left_;
	  float*right_;
	  float leftr_;
	  float rightr_;
	  bool comp_;
	public:

	  __device__ CompareExchanger(){};

	  __device__ void low_load( float*const left){
	    this->left_ = left;
	    this->leftr_ = *left;
	  }

	  __device__ void high_load( float*const right){
	    this->right_ = right;
	    this->rightr_ = *right;
	  }

	  __device__ void compare(){
	    this->comp_ = (this->leftr_ > this->rightr_);
	  }

	  __device__ void low_store(){
	    if(this->comp_){
	      *(this->left_) = this->rightr_;
	    }
	  }

	  __device__ void high_store(){
	    if(this->comp_){
	      *(this->right_) = this->leftr_;
	    }
	  }

	};



	/** @brief load
	 *
	 */
	class GallopingCompareExchangerToLeft{
        public:
	  float value_;
	  float leftr_;
	  bool comp_;
	public:
	  __device__ GallopingCompareExchangerToLeft(float value)
	    :value_(value){
	  }


	  __device__ void load(const float* const left){
	    this->leftr_=*left;
	  }

	  __device__ void compare(){
	    this->comp_ = this->leftr_>this->value_;
	  }

	  __device__ void store(float* const right ){
	    *right = this->comp_? this->leftr_: this->value_;
	    // if not comp_ do nothing.
	    this->value_ = this->comp_?  this->value_: this->leftr_;
	  }

	  __device__ float get_value()const {
	    return this->value_;
	  }

	};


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



	template<int nthreads_per_chain>
	__device__ void async_load_element(
	    thread_tile_T<nthreads_per_chain> thread_tile,
	    float *& list_next_load,
	    const int base_gap,
	    float * const  buffer,
	    int& async_ibuffer_next_load,
	    int  buffer_size
	){
	  cg::memcpy_async(thread_tile, buffer+async_ibuffer_next_load, list_next_load, sizeof(float));
	  list_next_load = list_next_load + base_gap*nthreads_per_chain;
	  async_ibuffer_next_load = add_to_index(async_ibuffer_next_load,nthreads_per_chain, buffer_size);
	  
	}



	/** @brief store a single element to the list into the buffer.
	 *
	 * stores an element and updates
	 */
	__device__ void store_element(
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
	__device__ void lockstep_store_element(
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



	/** @brief calculates the total overlap of a convex tile with the neighboring tile for a single chain
	 *
	 *
	 */
	__device__ __host__ int calculate_convex_overlap_per_chain(
	    const int* const gaps,
	    const int ngaps
	){
	  int sum =0;
	  for(int igap =0; igap<ngaps;++igap){
	    sum += gaps[igap];
	  }
	  return sum;
	}



	/** @brief calculates the total overlap of a convex macrotile with the neighboring tile
	 *
	 * the value is for the overlap at one side
	 */
	__device__ __host__ int calculate_convex_overlap(
	    const int* const gaps,
	    const int ngaps,
	    const int base_gap
	){
	  return calculate_convex_overlap_per_chain(gaps, ngaps)*base_gap;
	}



	/** @brief calculates the static size of the plow in the shared buffer
	 *
	 * "static" means it is excluding the elements to be loaded before the elements are unloaded.
	 */
	__device__ __host__ int calculate_static_plow_footprint(
	    const int* const  gaps,
	    const int ngaps,
	    const int nthreads_per_chain
	){
	  int footprint = 0;
	  for (int igap=0; igap < ngaps; ++igap){
	    footprint += gaps[igap];
	  }

	  // currently the outer if is useless. but in structure it is important
	  if(nthreads_per_chain==4){
	    if(ngaps==4){
	      return footprint;
	    } else if (ngaps==8){
	      return footprint+nthreads_per_chain;
	    } else{
	      assert(false);
	    }
	  } else if(nthreads_per_chain==8){
	    if(ngaps==4){
	      return footprint;
	    } else if (ngaps==8){
	      return footprint+nthreads_per_chain;
	    } else{
	      assert(false);
	    }
	  }else {
	    assert(false);
	  }
	}


	/** @brief calculates the dynamic size of the plow in the shared buffer
	 *
	 * "dynamic" means it is including the elements to be loaded before the next elements are unloaded.
	 */
	template<int nthreads_per_chain=4>
	__device__ __host__ int calculate_dynamic_plow_footprint(
	    const int* const  gaps,
	    const int ngaps
	){
	  return calculate_static_plow_footprint(gaps, ngaps, nthreads_per_chain)+nthreads_per_chain;
	}



	/** @brief advance the plow a single element
	 *
	 * not prepared to interleave from multiple threads.
	 */
	__device__ void advance_plow(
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


	template<int nthreads_per_chain, int ...gaps>
	__device__ void lockstep_execute_plow(
	    thread_tile_T<nthreads_per_chain> thread_tile,
	    float*const buffer,
	    const int ibuffer_next_load,
	    const int buffer_size
	);



	template<>
	__device__ void lockstep_execute_plow<4,1,2,3,6,9,18,27,54>(
	    thread_tile_T<4> thread_tile,
	    float*const buffer,
	    const int ibuffer_next_load,
	    const int buffer_size
	){
	  constexpr int nthreads_per_chain = 4;
	  // these three gaps have to be handled via normal kernels
	  constexpr int gap0=1;
	  constexpr int gap1=2;
	  constexpr int gap2=3;
	  // between them is a gap of nthreads_per_chain

	  // these gaps can be handled by a galloping kernel
	  constexpr int gap3=6;
	  constexpr int gap4=9;
	  constexpr int gap5=18;
	  constexpr int gap6=27;
	  constexpr int gap7=54;




	  int upper_offset = sub_from_index(ibuffer_next_load,thread_tile.num_threads(),buffer_size);

	  GallopingCompareExchangerToLeft gcer(buffer[upper_offset]);
	  CompareExchanger cer2{};
	  CompareExchanger cer1{};
	  CompareExchanger cer0{};

	  const int gcer_index0 =sub_from_index(upper_offset,gap7,buffer_size);
	  const int gcer_index1=sub_from_index(upper_offset,gap7+gap6,buffer_size);
	  const int gcer_index2=sub_from_index(upper_offset,gap7+gap6+gap5,buffer_size);
	  const int gcer_index3=sub_from_index(upper_offset,gap7+gap6+gap5+gap4,buffer_size);
	  const int gcer_index4=sub_from_index(upper_offset,gap7+gap6+gap5+gap4+gap3,buffer_size);

	  const int gap2_upper_index = sub_from_index(upper_offset,gap7+gap6+gap5+gap4+gap3+nthreads_per_chain, buffer_size);
	  const int gap2_lower_index = sub_from_index(upper_offset,gap7+gap6+gap5+gap4+gap3+gap2+nthreads_per_chain, buffer_size);
	  const int gap1_upper_index = gap2_lower_index;
	  const int gap1_lower_index = sub_from_index(upper_offset,gap7+gap6+gap5+gap4+gap3+gap2+gap1+nthreads_per_chain, buffer_size);
	  const int gap0_upper_index = gap1_lower_index;
	  const int gap0_lower_index = sub_from_index(upper_offset,gap7+gap6+gap5+gap4+gap3+gap2+gap1+gap0+nthreads_per_chain, buffer_size);


	  thread_tile.sync();
	  cer2.low_load(buffer+gap2_lower_index);
	  cer2.high_load(buffer+gap2_upper_index);
	  cer2.compare();

	  gcer.load(buffer+ gcer_index0);
	  gcer.compare();
	  thread_tile.sync();
	  cer2.low_store();
	  thread_tile.sync();
	  cer2.high_store();
	  thread_tile.sync();
	  gcer.store(buffer+upper_offset);

	  thread_tile.sync();
	  cer1.low_load(buffer+gap1_lower_index);
	  cer1.high_load(buffer+gap1_upper_index);
	  cer1.compare();

	  gcer.load(buffer+ gcer_index1);
	  gcer.compare();
	  thread_tile.sync();
	  cer1.low_store();
	  thread_tile.sync();
	  cer1.high_store();
	  thread_tile.sync();
	  gcer.store(buffer+gcer_index0);

	  thread_tile.sync();
	  cer0.low_load(buffer+gap0_lower_index);
	  cer0.high_load(buffer+gap0_upper_index);
	  cer0.compare();

	  gcer.load(buffer+ gcer_index2);
	  gcer.compare();
	  thread_tile.sync();
	  cer0.low_store();
	  thread_tile.sync();
	  cer0.high_store();
	  thread_tile.sync();
	  gcer.store(buffer+gcer_index1);

	  gcer.load(buffer+ gcer_index3);
	  gcer.compare();
	  gcer.store(buffer+gcer_index2);

	  gcer.load(buffer+ gcer_index4);
	  gcer.compare();
	  gcer.store(buffer+gcer_index3);

	  buffer[gcer_index4]=gcer.get_value();





	  //execute_gaps_lockstep<nthreads_per_chain, gaps...>(thread_tile, upper_offset, buffer, buffer_size);
	}



	template<>
	__device__ void lockstep_execute_plow<4,1,2,3,6>(
	    thread_tile_T<4> thread_tile,
	    float*const buffer,
	    const int ibuffer_next_load,
	    const int buffer_size
	){

	  // these  gaps have to be handled via normal kernels
	  constexpr int gap0=1;
	  constexpr int gap1=2;
	  constexpr int gap2=3;
	  // between them is a gap of nthreads_per_chain


	  // these gaps can be handled by a galloping kernel
	  // but handling a single gap via galloping kernel doesn't make sense.
	  constexpr int gap3=6;

	  int upper_offset = sub_from_index(ibuffer_next_load,thread_tile.num_threads(),buffer_size);

	  const int gap3_upper_index = upper_offset;
	  const int gap3_lower_index = sub_from_index(upper_offset,gap3, buffer_size);
	  const int gap2_upper_index = gap3_lower_index;
	  const int gap2_lower_index = sub_from_index(upper_offset,gap3+gap2, buffer_size);
	  const int gap1_upper_index = gap2_lower_index;
	  const int gap1_lower_index = sub_from_index(upper_offset,gap3+gap2+gap1, buffer_size);
	  const int gap0_upper_index = gap1_lower_index;
	  const int gap0_lower_index = sub_from_index(upper_offset,gap3+gap2+gap1+gap0, buffer_size);


	  CompareExchanger cer3{};
	  thread_tile.sync();
	  cer3.low_load(buffer+gap3_lower_index);
	  cer3.high_load(buffer+gap3_upper_index);
	  cer3.compare();
	  thread_tile.sync();
	  cer3.low_store();
	  thread_tile.sync();
	  cer3.high_store();
	  thread_tile.sync();

	  CompareExchanger cer2{};
	  thread_tile.sync();
	  cer2.low_load(buffer+gap2_lower_index);
	  cer2.high_load(buffer+gap2_upper_index);
	  cer2.compare();
	  thread_tile.sync();
	  cer2.low_store();
	  thread_tile.sync();
	  cer2.high_store();
	  thread_tile.sync();

	  CompareExchanger cer1{};
	  thread_tile.sync();
	  cer1.low_load(buffer+gap1_lower_index);
	  cer1.high_load(buffer+gap1_upper_index);
	  cer1.compare();
	  thread_tile.sync();
	  cer1.low_store();
	  thread_tile.sync();
	  cer1.high_store();
	  thread_tile.sync();

	  CompareExchanger cer0{};
	  thread_tile.sync();
	  cer0.low_load(buffer+gap0_lower_index);
	  cer0.high_load(buffer+gap0_upper_index);
	  cer0.compare();
	  thread_tile.sync();
	  cer0.low_store();
	  thread_tile.sync();
	  cer0.high_store();
	  thread_tile.sync();



	}




	template<>
	__device__ void lockstep_execute_plow<8,1,2,3,6,9,18,27,54>(
	    thread_tile_T<8> thread_tile,
	    float*const buffer,
	    const int ibuffer_next_load,
	    const int buffer_size
	){
	  constexpr int nthreads_per_chain = 8;
	  // these  gaps have to be handled via normal kernels
	  constexpr int gap0=1;
	  constexpr int gap1=2;
	  constexpr int gap2=3;
	  constexpr int gap3=6;
	  // between them is a gap of nthreads_per_chain

	  // these gaps can be handled by a galloping kernel
	  constexpr int gap4=9;
	  constexpr int gap5=18;
	  constexpr int gap6=27;
	  constexpr int gap7=54;


	  int upper_offset = sub_from_index(ibuffer_next_load,thread_tile.num_threads(),buffer_size);


	  const int gcer_index0 =sub_from_index(upper_offset,gap7,buffer_size);
	  const int gcer_index1=sub_from_index(upper_offset,gap7+gap6,buffer_size);
	  const int gcer_index2=sub_from_index(upper_offset,gap7+gap6+gap5,buffer_size);
	  const int gcer_index3=sub_from_index(upper_offset,gap7+gap6+gap5+gap4,buffer_size);

	  const int gap3_upper_index = sub_from_index(upper_offset,gap7+gap6+gap5+gap4+nthreads_per_chain, buffer_size);
	  const int gap3_lower_index = sub_from_index(upper_offset,gap7+gap6+gap5+gap4+gap3+nthreads_per_chain, buffer_size);
	  const int gap2_upper_index = gap3_lower_index;
	  const int gap2_lower_index = sub_from_index(upper_offset,gap7+gap6+gap5+gap4+gap3+gap2+nthreads_per_chain, buffer_size);
	  const int gap1_upper_index = gap2_lower_index;
	  const int gap1_lower_index = sub_from_index(upper_offset,gap7+gap6+gap5+gap4+gap3+gap2+gap1+nthreads_per_chain, buffer_size);
	  const int gap0_upper_index = gap1_lower_index;
	  const int gap0_lower_index = sub_from_index(upper_offset,gap7+gap6+gap5+gap4+gap3+gap2+gap1+gap0+nthreads_per_chain, buffer_size);


	  GallopingCompareExchangerToLeft gcer(buffer[upper_offset]);
	  CompareExchanger cer3{};
	  CompareExchanger cer2{};
	  CompareExchanger cer1{};
	  CompareExchanger cer0{};

	  thread_tile.sync();
	  cer3.low_load(buffer+gap3_lower_index);
	  cer3.high_load(buffer+gap3_upper_index);
	  cer3.compare();

	  gcer.load(buffer+ gcer_index0);
	  gcer.compare();
	  thread_tile.sync();
	  cer1.low_store();
	  thread_tile.sync();
	  cer1.high_store();
	  thread_tile.sync();
	  thread_tile.sync();
	  cer3.low_store();
	  thread_tile.sync();
	  cer3.high_store();
	  gcer.store(buffer+upper_offset);

	  thread_tile.sync();
	  cer2.low_load(buffer+gap2_lower_index);
	  cer2.high_load(buffer+gap2_upper_index);
	  cer2.compare();

	  gcer.load(buffer+ gcer_index1);
	  gcer.compare();
	  thread_tile.sync();
	  cer2.low_store();
	  thread_tile.sync();
	  cer2.high_store();
	  gcer.store(buffer+gcer_index0);

	  thread_tile.sync();
	  cer1.low_load(buffer+gap1_lower_index);
	  cer1.high_load(buffer+gap1_upper_index);
	  cer1.compare();

	  gcer.load(buffer+ gcer_index2);
	  gcer.compare();
	  thread_tile.sync();
	  cer1.low_store();
	  thread_tile.sync();
	  cer1.high_store();
	  gcer.store(buffer+gcer_index1);

	  thread_tile.sync();
	  cer0.low_load(buffer+gap0_lower_index);
	  cer0.high_load(buffer+gap0_upper_index);
	  cer0.compare();

	  gcer.load(buffer+ gcer_index3);
	  gcer.compare();
	  thread_tile.sync();
	  cer0.low_store();
	  thread_tile.sync();
	  cer0.high_store();
	  gcer.store(buffer+gcer_index2);


	  buffer[gcer_index3]=gcer.get_value();







	  //execute_gaps_lockstep<nthreads_per_chain, gaps...>(thread_tile, upper_offset, buffer, buffer_size);
	}



	template<>
	__device__ void lockstep_execute_plow<8,1,2,3,6>(
	    thread_tile_T<8> thread_tile,
	    float*const buffer,
	    const int ibuffer_next_load,
	    const int buffer_size
	){
	  constexpr int nthreads_per_chain = 8;
	  // these  gaps have to be handled via normal kernels
	  constexpr int gap0=1;
	  constexpr int gap1=2;
	  constexpr int gap2=3;
	  constexpr int gap3=6;
	  // between them is a gap of nthreads_per_chain

	  const int upper_offset = sub_from_index(ibuffer_next_load,nthreads_per_chain,buffer_size);
	  const int gap3_upper_index = upper_offset;
	  const int gap3_lower_index = sub_from_index(upper_offset,gap3, buffer_size);
	  const int gap2_upper_index = gap3_lower_index;
	  const int gap2_lower_index = sub_from_index(upper_offset,gap3+gap2, buffer_size);
	  const int gap1_upper_index = gap2_lower_index;
	  const int gap1_lower_index = sub_from_index(upper_offset,gap3+gap2+gap1, buffer_size);
	  const int gap0_upper_index = gap1_lower_index;
	  const int gap0_lower_index = sub_from_index(upper_offset,gap3+gap2+gap1+gap0, buffer_size);


	  CompareExchanger cer3{};
	  thread_tile.sync();
	  cer3.low_load(buffer+gap3_lower_index);
	  cer3.high_load(buffer+gap3_upper_index);
	  cer3.compare();
	  thread_tile.sync();
	  cer3.low_store();
	  thread_tile.sync();
	  cer3.high_store();
	  thread_tile.sync();

	  CompareExchanger cer2{};
	  thread_tile.sync();
	  cer2.low_load(buffer+gap2_lower_index);
	  cer2.high_load(buffer+gap2_upper_index);
	  cer2.compare();
	  thread_tile.sync();
	  cer2.low_store();
	  thread_tile.sync();
	  cer2.high_store();
	  thread_tile.sync();

	  CompareExchanger cer1{};
	  thread_tile.sync();
	  cer1.low_load(buffer+gap1_lower_index);
	  cer1.high_load(buffer+gap1_upper_index);
	  cer1.compare();
	  thread_tile.sync();
	  cer1.low_store();
	  thread_tile.sync();
	  cer1.high_store();
	  thread_tile.sync();

	  CompareExchanger cer0{};
	  thread_tile.sync();
	  cer0.low_load(buffer+gap0_lower_index);
	  cer0.high_load(buffer+gap0_upper_index);
	  cer0.compare();
	  thread_tile.sync();
	  cer0.low_store();
	  thread_tile.sync();
	  cer0.high_store();
	  thread_tile.sync();

	}



	template<int nthreads_per_chain, int ...gaps>
	__device__  void lockstep_advance_plow(
	    const int nsteps,
	    thread_tile_T<nthreads_per_chain> thread_tile,
	    float *& list_next_load,
	    float *& list_next_unload,
	    const int base_gap,
	    float * const buffer,
	    int& ibuffer_next_load,
	    int& ibuffer_next_unload,
	    const int buffer_size
	){
	  
	  lockstep_load_element<nthreads_per_chain>( thread_tile,list_next_load, base_gap, buffer, ibuffer_next_load, buffer_size);

	  // the 
	  int async_ibuffer_next_load = ibuffer_next_load;
	  thread_tile.sync();
	  for (int istep=0; istep < nsteps-1  ; istep++){
	    async_load_element<nthreads_per_chain>(thread_tile, list_next_load, base_gap,buffer, async_ibuffer_next_load, buffer_size);
	    lockstep_execute_plow<nthreads_per_chain, gaps...>(thread_tile, buffer, ibuffer_next_load,buffer_size);
	    lockstep_store_element<nthreads_per_chain>(thread_tile,list_next_unload, base_gap, buffer, ibuffer_next_unload, buffer_size);
	    cg::wait(thread_tile);
	    ibuffer_next_load = async_ibuffer_next_load;
	  }
	  lockstep_execute_plow<nthreads_per_chain, gaps...>(thread_tile, buffer, ibuffer_next_load,buffer_size);
	  lockstep_store_element<nthreads_per_chain>(thread_tile,list_next_unload, base_gap, buffer, ibuffer_next_unload, buffer_size);
	}



	template<int nthreads_per_chain, int...gaps_>
	__device__ void expand_plow(
	    float *& list_next_load,
	    const int base_gap,
	    const int* const gaps,
	    const int ngaps,
	    float *const buffer,
	    int& ibuffer_next_load,
	    const int buffer_size
	);



	template<>
	__device__ void expand_plow<4,1,2,3,6>(
	    float *& list_next_load,
	    const int base_gap,
	    const int* const gaps,
	    const int ngaps,
	    float *const buffer,
	    int& ibuffer_next_load,
	    const int buffer_size
	){
	  // nothing to do,
	}


	template<>
	__device__ void expand_plow<4,1,2,3,6,9,18,27,54>(
	    float *& list_next_load,
	    const int base_gap,
	    const int* const gaps,
	    const int ngaps,
	    float *const buffer,
	    int& ibuffer_next_load,
	    const int buffer_size
	){
	  constexpr int nthreads_per_gap=4;
	  constexpr int break_at=3; //  break between gap[2]=3 and gap[3]=6
	  for(int iexecution = 0; iexecution<nthreads_per_gap; ++iexecution){
	    load_element(
		list_next_load,
		base_gap,
		buffer,
		ibuffer_next_load,
		buffer_size
	    );

	    execute_plow(
		buffer,
		ibuffer_next_load,
		buffer_size,
		gaps+break_at,
		ngaps-break_at);

	  }
	}




	template<>
	__device__ void expand_plow<8,1,2,3,6>(
	    float *& list_next_load,
	    const int base_gap,
	    const int* const gaps,
	    const int ngaps,
	    float *const buffer,
	    int& ibuffer_next_load,
	    const int buffer_size
	){
	  // nothing to do,
	}



	template<>
	__device__ void expand_plow<8,1,2,3,6,9,18,27,54>(
	    float *& list_next_load,
	    const int base_gap,
	    const int* const gaps,
	    const int ngaps,
	    float *const buffer,
	    int& ibuffer_next_load,
	    const int buffer_size
	){
	  constexpr int nthreads_per_gap=8;
	  constexpr int break_at=4; //  break between gap[3]=6 and gap[4]=9
	  for(int iexecution = 0; iexecution<nthreads_per_gap; ++iexecution){
	    load_element(
		list_next_load,
		base_gap,
		buffer,
		ibuffer_next_load,
		buffer_size
	    );

	    execute_plow(
		buffer,
		ibuffer_next_load,
		buffer_size,
		gaps+break_at,
		ngaps-break_at);

	  }
	}



	template<int nthread_per_chain, int ... gaps_>
	__device__ void compress_plow(
	    float *& list_next_unload,
	    const int base_gap,
	    const int * const gaps,
	    const int ngaps,
	    float* const buffer,
	    int& ibuffer_next_unload,
	    const int buffer_size
	);



	template<>
	__device__ void compress_plow<4,1,2,3,6>(
	    float *& list_next_unload,
	    const int base_gap,
	    const int * const gaps,
	    const int ngaps,
	    float* const buffer,
	    int& ibuffer_next_unload,
	    const int buffer_size
	){
	  //nothing to do.
	}



	template<>
	__device__ void compress_plow<4,1,2,3,6,9,18,27,54>(
	    float *& list_next_unload,
	    const int base_gap,
	    const int * const gaps,
	    const int ngaps,
	    float* const buffer,
	    int& ibuffer_next_unload,
	    const int buffer_size
	){
	  constexpr int nthreads_per_chain=4;
	  constexpr int break_at=3;
	  constexpr int gap0=1;
	  constexpr int gap1=2;
	  constexpr int gap2=3;

	  int plow_end = add_to_index(ibuffer_next_unload,1+gap0+gap1+gap2, buffer_size );
	  for(int iexecution=0; iexecution<nthreads_per_chain;++iexecution){
	    execute_plow(buffer, plow_end, buffer_size, gaps, break_at);
	    store_element(list_next_unload,
			  base_gap,
			  buffer,
			  ibuffer_next_unload,
			  buffer_size);
	    plow_end = add_to_index(plow_end,1, buffer_size );

	  }
	}



	template<>
	__device__ void compress_plow<8,1,2,3,6>(
	    float *& list_next_unload,
	    const int base_gap,
	    const int * const gaps,
	    const int ngaps,
	    float* const buffer,
	    int& ibuffer_next_unload,
	    const int buffer_size
	){
	  //nothing to do.
	}



	template<>
	__device__ void compress_plow<8,1,2,3,6,9,18,27,54>(
	    float *& list_next_unload,
	    const int base_gap,
	    const int * const gaps,
	    const int ngaps,
	    float* const buffer,
	    int& ibuffer_next_unload,
	    const int buffer_size
	){
	  constexpr int nthreads_per_chain=8;
	  constexpr int break_at=4;
	  constexpr int gap0=1;
	  constexpr int gap1=2;
	  constexpr int gap2=3;
	  constexpr int gap3=6;
	  int plow_end = add_to_index(ibuffer_next_unload,1+gap0+gap1+gap2+gap3, buffer_size );
	  for(int iexecution=0; iexecution<nthreads_per_chain;++iexecution){
	    execute_plow(buffer, plow_end, buffer_size, gaps, break_at);
	    store_element(list_next_unload,
			  base_gap,
			  buffer,
			  ibuffer_next_unload,
			  buffer_size);
	    plow_end = add_to_index(plow_end,1, buffer_size );
	  }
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
	    const int * gaps,
	    const int   ngaps,
	    float *const buffer,
	    int & ibuffer_next_load,
	    int & ibuffer_next_unload,
	    const int buffer_size,
	    const int convex_overlap,
	    const int nthreads_per_chain
	){
	  // its just storing all the remaininng elements.
	  for(int i=0; i<convex_overlap; i++){
	    store_element(list_next_unload,
			  base_gap,
			  buffer,
			  ibuffer_next_unload,
			  buffer_size);
	  }
	}



	template<int gap0,int ...gaps>
	__device__ void fill_gaps_buffer(int* const gaps_buffer){
	  *gaps_buffer = gap0;
	  if constexpr(sizeof...(gaps)>0){
	    fill_gaps_buffer<gaps...>(gaps_buffer+1);
	    return ;
	  } else{
	    return;
	  }
	}



	/** @brief execute a plow for some macro tiles with both ends being blocked.
	 *
	 * each row of blocks handles another macro tile.
	 *   each colum handles another chain.
	 */
	template<int nthreads_per_chain=1, int...gaps>
	__global__ void sort_blocked_blocked(
	    float* const list,          /// pointer to the list
	    const int list_size,        /// length of the list
	    const int first_tile_start, /// where the first tile starts
	    const int chain_offset,     /// do not handle chain_offset chains.
	    const int tile_size,        /// size of a tile
	    const int tile_skip,        /// distance between the start of a one tile to the next
	    const int base_gap          /// base gap.
	){
	  // otherwise we might get problems with alignment in shared memory
	  static_assert(sizeof(int)==sizeof(float));
	  constexpr int ngaps = sizeof...(gaps);
	  using thread_tile_t = thread_tile_T<nthreads_per_chain>;
	  // memory reserved for all buffers for all chains.
	  // must be blockDim.x*buffer_size
	  extern __shared__ char memory[] ;

	  int * gaps_buffer = reinterpret_cast<int*>(memory);
	  float * buffers = reinterpret_cast<float*>(memory+ngaps*sizeof(int));

	  fill_gaps_buffer<gaps...>(gaps_buffer);


	  cg::thread_block block_group = cg::this_thread_block();
	  thread_tile_t thread_tile = cg::tiled_partition<nthreads_per_chain, cg::thread_block>(block_group);


	  const int plow_footprint = calculate_dynamic_plow_footprint<nthreads_per_chain>(gaps_buffer, ngaps);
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
	    const int nadvances = nelements_to_load-calculate_static_plow_footprint(gaps_buffer,ngaps,nthreads_per_chain);
	    const int nsteps = (nadvances)/nthreads_per_chain;
	    const int advance_remainder = nadvances% nthreads_per_chain;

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
	      expand_plow<nthreads_per_chain,gaps...>(
		  list_next_load,
		  base_gap,
		  gaps_buffer,
		  ngaps,
		  buffer,
		  ibuffer_next_load,
		  buffer_size
	      );
	    }

	    list_next_load = thread_tile.shfl(list_next_load, 0) + thread_tile.thread_rank()*base_gap;
	    list_next_unload = thread_tile.shfl(list_next_unload,0)+ thread_tile.thread_rank()*base_gap;
	    ibuffer_next_load = add_to_index(thread_tile.shfl(ibuffer_next_load,0),thread_tile.thread_rank(), buffer_size);
	    ibuffer_next_unload = add_to_index(thread_tile.shfl(ibuffer_next_unload,0),thread_tile.thread_rank(), buffer_size);
	    lockstep_advance_plow<nthreads_per_chain,gaps...>(
		nsteps,
		thread_tile,
		list_next_load,
		list_next_unload,
		base_gap,
		buffer,
		ibuffer_next_load,
		ibuffer_next_unload,
		buffer_size);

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
	      compress_plow<nthreads_per_chain, gaps...>(
		  list_next_unload,
		  base_gap,
		  gaps_buffer,
		  ngaps,
		  buffer,
		  ibuffer_next_unload,
		  buffer_size
	      );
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
	template<int nthreads_per_chain=1, int...gaps>
	__global__ void sort_convex_convex(
	    float * const list,          /// pointer to the list
	    const int list_size,        /// length of the list
	    const int first_tile_start, /// where the first tile starts
	    const int chain_offset,     /// do not handle chain_offset chains.
	    const int tile_size,        /// size of a tile
	    const int tile_skip,        /// distance between the start of a one tile to the next
	    const int base_gap          /// base gap.
	){

	  // this assumption allows us
	  static_assert(sizeof(float)==sizeof(int));

	  constexpr int ngaps = sizeof...(gaps);
	  using thread_tile_t = thread_tile_T<nthreads_per_chain>;
	  // memory reserved for all buffers for all chains.
	  // must be blockDim.x*buffer_size
	  extern __shared__ char memory[] ;

	  int * gaps_buffer = reinterpret_cast<int*>(memory);
	  float * buffers = reinterpret_cast<float*>(memory+ngaps*sizeof(int));

	  fill_gaps_buffer<gaps...>(gaps_buffer);
	  cg::thread_block block_group = cg::this_thread_block();
	  thread_tile_t thread_tile = cg::tiled_partition<nthreads_per_chain, cg::thread_block>(block_group);


	  const int plow_footprint = calculate_dynamic_plow_footprint<nthreads_per_chain>(gaps_buffer, ngaps);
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

	    float* list_next_load = list + current_tile_start+ichain - calculate_convex_overlap(gaps_buffer,ngaps,base_gap);
	    float* list_next_unload = list_next_load;

	    const int nadvances = nelements_to_load+calculate_convex_overlap_per_chain(gaps_buffer, ngaps)-calculate_static_plow_footprint(gaps_buffer,ngaps,nthreads_per_chain);
	    // number of steps in the advance phase


	    const int nsteps = nadvances/nthreads_per_chain;
	    const int advance_remainder = (nadvances)% nthreads_per_chain;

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
	      expand_plow<nthreads_per_chain,gaps...>(
		  list_next_load,
		  base_gap,
		  gaps_buffer,
		  ngaps,
		  buffer,
		  ibuffer_next_load,
		  buffer_size
	      );
	    }
	    list_next_load = thread_tile.shfl(list_next_load, 0) + thread_tile.thread_rank()*base_gap;
	    list_next_unload = thread_tile.shfl(list_next_unload,0)+ thread_tile.thread_rank()*base_gap;
	    ibuffer_next_load = add_to_index(thread_tile.shfl(ibuffer_next_load,0),thread_tile.thread_rank(), buffer_size);
	    ibuffer_next_unload = add_to_index(thread_tile.shfl(ibuffer_next_unload,0),thread_tile.thread_rank(),buffer_size);

	    lockstep_advance_plow<nthreads_per_chain,gaps...>(
		nsteps,
		thread_tile,
		list_next_load,
		list_next_unload,
		base_gap,
		buffer,
		ibuffer_next_load,
		ibuffer_next_unload,
		buffer_size);

	    if(thread_tile.thread_rank() == 0){
	      compress_plow<nthreads_per_chain, gaps...>(
		  list_next_unload,
		  base_gap,
		  gaps_buffer,
		  ngaps,
		  buffer,
		  ibuffer_next_unload,
		  buffer_size
	      );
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
		  calculate_convex_overlap_per_chain(gaps_buffer,ngaps),
		  nthreads_per_chain
	      );
	    }
	  }

	}




	template <int nthreads>
	__host__ void select_sort_convex_convex(
	    const dim3 grid,
	    const int block_size,
	    const int shared_memory,
	    const cudaStream_t stream,
	    float* const list,
	    const int list_size,
	    const MacroTileSeries tile_series,
	    const int chain_offset,
	    int * const relative_gaps,
	    const int* const relative_gaps_host,
	    const int base_gap,
	    const int ngaps_
	){
	  if (compare_gap_sequence(ngaps_,relative_gaps_host,std::array<int,static_cast<int>(8)>{{1,2,3,6,9,18,27,54}} ) )
	    {
	      sort_convex_convex<nthreads,1,2,3,6,9,18,27,54>
		<<<
		  grid,
		    block_size,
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
		    base_gap
		);
	    }
	  else if (compare_gap_sequence(ngaps_,relative_gaps_host,std::array<int,static_cast<int>(4)>{{1,2,3,6}} ) )
	    {
	      sort_convex_convex<nthreads,1,2,3,6>
		<<<
		  grid,
		    block_size,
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
		    base_gap
		);
	    }
 	  else{
	    throw unhandled_parameter();
	  }
	}




	template <int nthreads>
	__host__ void select_sort_blocked_blocked(
	    const dim3 grid,
	    const int block_size,
	    const int shared_memory,
	    const cudaStream_t stream,
	    float* const list,
	    const int list_size,
	    const MacroTileSeries tile_series,
	    const int chain_offset,
	    int * const relative_gaps,
	    const int * const relative_gaps_host,
	    const int base_gap,
	    const int ngaps_
	){
	  if (compare_gap_sequence(ngaps_,relative_gaps_host,std::array<int,static_cast<int>(8)>{{1,2,3,6,9,18,27,54}} ) ){
	    sort_blocked_blocked<nthreads,1,2,3,6,9,18,27,54>
	      <<<
		grid,
		  block_size,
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
        	  base_gap
	      );
	  } else if (compare_gap_sequence(ngaps_,relative_gaps_host,std::array<int,static_cast<int>(4)>{{1,2,3,6}} ) ){
	    sort_blocked_blocked<nthreads,1,2,3,6>
	      <<<
		grid,
		  block_size,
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
        	  base_gap
	      );
	  } else {
	    throw unhandled_parameter();
	  };
	}

      } // namespace



      int determine_convex_overlap(
	  const int* const gaps,
	  const int ngaps,
	  const int base_gap
      ){
	return calculate_convex_overlap(gaps, ngaps, base_gap);
      }



      int determine_dynamic_plow_footprint(
	  const int * const  relative_gaps,
	  const int nrelative_gaps,
	  const int nthreads_per_chain
      ){
	switch(nthreads_per_chain){
	case 4:
	  {
	    constexpr int nthreads_per_chain_ = 4;
	    return calculate_dynamic_plow_footprint<nthreads_per_chain_>(
		relative_gaps,
		nrelative_gaps);
	  }
	  break;
	case 8:
	  {
	    constexpr int nthreads_per_chain_ = 8;
	    return calculate_dynamic_plow_footprint<nthreads_per_chain_>(
		relative_gaps,
		nrelative_gaps);
	  }
	  break;
	default:
	  throw unhandled_parameter();// we arent perpared for other nthreads_per_chain
	}
      }



      int calculate_total_buffer_size_bytes(
	  const int * const gaps,
	  const int  ngaps,
	  const int nthreads_per_chain,
	  const int nchains_per_block
      ){
	static_assert(sizeof(float)==sizeof(int));
	const int the_plow_footprint = determine_dynamic_plow_footprint(gaps, ngaps, nthreads_per_chain);
	int total_buffer_size_elements =0;
	switch(nthreads_per_chain){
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
	default:
	  throw unhandled_parameter();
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
	    select_sort_blocked_blocked<nthreads>(
		grid,
		nchains_per_block*nthreads_per_chain,
		shared_memory,
		stream,
	        list,
		list_size,
		tile_series,
		chain_offset,
		relative_gaps,
		relative_gaps_host,
		base_gap,
		nrelative_gaps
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
	    select_sort_blocked_blocked<nthreads>(
		grid,
		nchains_per_block*nthreads_per_chain,
		shared_memory,
		stream,
	        list,
		list_size,
		tile_series,
		chain_offset,
		relative_gaps,
		relative_gaps_host,
		base_gap,
		nrelative_gaps
	    );
	  }
	  break;
	default:
	  throw unhandled_parameter();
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
	switch(nthreads_per_chain){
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
	    select_sort_convex_convex<nthreads>(
		grid,
		nchains_per_block*nthreads_per_chain,
		shared_memory,
		stream,
	        list,
		list_size,
		tile_series,
		chain_offset,
		relative_gaps,
		relative_gaps_host,
		base_gap,
		nrelative_gaps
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
	    select_sort_convex_convex<nthreads>(
		grid,
		nchains_per_block*nthreads_per_chain,
		shared_memory,
		stream,
	        list,
		list_size,
		tile_series,
		chain_offset,
		relative_gaps,
		relative_gaps_host,
		base_gap,
		nrelative_gaps
	    );
	  }
	  break;
	default:
	  throw unhandled_parameter();
	}
      }
    }// namespace async_interleaved_lifted_galloping_kernels

  } // namespace internal
} // namespace prattsort
