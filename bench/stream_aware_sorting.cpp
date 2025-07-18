#include <benchmark/benchmark.h>

#include <cmath>
#include  <iostream>


#include "prattsort/stream_aware_sorter_implementation.hpp"
#include "prattsort/basic_sort.hpp"
#include "utility/fill_sort.hpp"


static void BM_stream_aware_extracted_chain_simple_configuration_e20M(benchmark::State& state){
  using namespace prattsort::internal;
  using namespace prattsort_utility;
  constexpr int nelements = 20'000'000;
  std::vector<float> list(nelements);
  const int seed = 4243414;
  random_fill(list, seed, 20'000'000);

  auto list_on_device_uptr  = sync_copy_to_device(list);

  const int base_gap = static_cast<int>(std::pow(2.0,state.range(1)));
  auto generator = prattsort::RowwisePassGenerator((nelements+base_gap-1)/base_gap);
  std::vector<int> relative_gaps{};
  while(not generator.is_exhausted()){
    relative_gaps.insert(relative_gaps.begin(),generator.next());
  }
  state.counters["base_gap pow2"] = state.range(1);
  state.counters["base_gap pow3"] = 0;
  state.counters["number of gaps"] = relative_gaps.size();
  
  
  auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);


  cudaStream_t stream1;
  cudaStreamCreate(&stream1);

  
  const int nchains_per_block = state.range(0) ;
  const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block; 
  state.counters["nchains_per_block"] = nchains_per_block;
  state.counters["nthreads_per_chain"] = 1;
  state.counters["blockDim.x"] = nblocks;
  state.counters["blockDim.y"] = 1;
  
  for(auto _: state){
    // cudaEvent_t start, stop;
    // cudaEventCreate(&start);
    // cudaEventCreate(&stop);
    // cudaEventRecord(start, stream1);
    sort_extracted_chain_simple_config(stream1,
				       list_on_device_uptr.get(),
				       list.size(),
				       base_gap,
				       relative_gaps_on_device_uptr.get(),
				       relative_gaps.data(),
				       relative_gaps.size(),
				       nchains_per_block,
				       nblocks
				       );
    // cudaEventRecord(stop,stream1);
    cudaStreamSynchronize(stream1);
    // float time_passed = 0;
    // cudaEventElapsedTime(&time_passed, start, stop);
    // cudaEventDestroy(start);
    // cudaEventDestroy(stop);
    
  }

}



static void BM_stream_aware_extracted_chain_tiled_block_e20M(benchmark::State& state){
  using namespace prattsort::internal;
  using namespace prattsort_utility;
  constexpr int nelements = 20'000'000;
  std::vector<float> list(nelements);
  const int seed = 4243414;
  random_fill(list, seed, 20'000'000);

  auto list_on_device_uptr  = sync_copy_to_device(list);

  const int base_gap = static_cast<int>(std::pow(2.0,state.range(1)));
  auto generator = prattsort::RowwisePassGenerator((nelements+base_gap-1)/base_gap);
  std::vector<int> relative_gaps{};
  while(not generator.is_exhausted()){
    relative_gaps.insert(relative_gaps.begin(),generator.next());
  }
  state.counters["base_gap pow2"] = state.range(1);
  state.counters["base_gap pow3"] = 0 ;
  state.counters["number of gaps"] = relative_gaps.size();
  
  auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);


  cudaStream_t stream1;
  cudaStreamCreate(&stream1);

  
  const int nchains_per_block = state.range(0) ;
  const int nthreads_per_chain = 32/nchains_per_block;
  const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block; 
  state.counters["nchains_per_block"] = nchains_per_block;
  state.counters["nthreads_per_chain"] = nthreads_per_chain;
  state.counters["blockDim.x"] = nblocks;
  state.counters["blockDim.y"] = 1;
    for(auto _: state){
    // cudaEvent_t start, stop;
    // cudaEventCreate(&start);
    // cudaEventCreate(&stop);
    // cudaEventRecord(start, stream1);
    sort_extracted_chain_tiled_block(stream1,
				     list_on_device_uptr.get(),
				     list.size(),
				     base_gap,
				     relative_gaps_on_device_uptr.get(),
				     relative_gaps.data(),
				     relative_gaps.size(),
				     nchains_per_block,
				     nthreads_per_chain,
				     nblocks
				     );
    // cudaEventRecord(stop,stream1);
    cudaStreamSynchronize(stream1);
    // float time_passed = 0;
    // cudaEventElapsedTime(&time_passed, start, stop);
    // cudaEventDestroy(start);
    // cudaEventDestroy(stop);
    
  }

}



static void BM_stream_aware_extracted_chain_galloping_kernel_e20M(benchmark::State& state){
  using namespace prattsort::internal;
  using namespace prattsort_utility;
  constexpr int nelements = 20'000'000;
  std::vector<float> list(nelements);
  const int seed = 4243414;
  random_fill(list, seed, 20'000'000);

  auto list_on_device_uptr  = sync_copy_to_device(list);

  const int base_gap = static_cast<int>(std::pow(2.0,state.range(1)));
  auto generator = prattsort::RowwisePassGenerator((nelements+base_gap-1)/base_gap);
  std::vector<int> relative_gaps{};
  while(not generator.is_exhausted()){
    relative_gaps.insert(relative_gaps.begin(),generator.next());
  }
  state.counters["base_gap pow2"] = state.range(1);
  state.counters["base_gap pow3"] = 0;
  state.counters["number of gaps"] = relative_gaps.size();

  auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);


  cudaStream_t stream1;
  cudaStreamCreate(&stream1);

  
  const int nchains_per_block = state.range(0) ;
  const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block;
  state.counters["nchains_per_block"] = nchains_per_block;
  state.counters["nthreads_per_chain"] = 1;
  state.counters["blockDim.x"] = nblocks;
  state.counters["blockDim.y"] = 1;
  
  for(auto _: state){
    // cudaEvent_t start, stop;
    // cudaEventCreate(&start);
    // cudaEventCreate(&stop);
    // cudaEventRecord(start, stream1);
    sort_extracted_chain_galloping_kernel(stream1,
					  list_on_device_uptr.get(),
					  list.size(),
					  base_gap,
					  relative_gaps_on_device_uptr.get(),
					  relative_gaps.data(),
					  relative_gaps.size(),
					  nchains_per_block,
					  nblocks
					  );
    // cudaEventRecord(stop,stream1);
    cudaStreamSynchronize(stream1);
    // float time_passed = 0;
    // cudaEventElapsedTime(&time_passed, start, stop);
    // cudaEventDestroy(start);
    // cudaEventDestroy(stop);
    
  }

}


static void BM_stream_aware_extracted_chain_tiled_block_with_galloping_kernel_e20M(benchmark::State& state){
  using namespace prattsort::internal;
  using namespace prattsort_utility;
  constexpr int nelements = 20'000'000;
  std::vector<float> list(nelements);
  const int seed = 4243414;
  random_fill(list, seed, 20'000'000);

  auto list_on_device_uptr  = sync_copy_to_device(list);

  const int base_gap = static_cast<int>(std::pow(2.0,state.range(1)));
  auto generator = prattsort::RowwisePassGenerator((nelements+base_gap-1)/base_gap);
  std::vector<int> relative_gaps{};
  while(not generator.is_exhausted()){
    relative_gaps.insert(relative_gaps.begin(),generator.next());
  }
  state.counters["base_gap pow2"] = state.range(1);
  state.counters["base_gap pow3"] = 0;
  state.counters["number of gaps"] = relative_gaps.size();

  auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);


  cudaStream_t stream1;
  cudaStreamCreate(&stream1);

  //|
  const int nchains_per_block = state.range(0) ;
  const int nthreads_per_chain = 32/nchains_per_block;
  const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block; 
  state.counters["nchains_per_block"] = nchains_per_block;
  state.counters["nthreads_per_chain"] = nthreads_per_chain;
  state.counters["blockDim.x"] = nblocks;
  state.counters["blockDim.y"] = 1;
  for(auto _: state){
    // cudaEvent_t start, stop;
    // cudaEventCreate(&start);
    // cudaEventCreate(&stop);
    // cudaEventRecord(start, stream1);
    sort_extracted_chain_tiled_block_with_galloping_kernel(
	stream1,
	list_on_device_uptr.get(),
	list.size(),
	base_gap,
	relative_gaps_on_device_uptr.get(),
	relative_gaps.data(),
	relative_gaps.size(),
	nchains_per_block,
	nthreads_per_chain,
	nblocks
    );
    // cudaEventRecord(stop,stream1);
    cudaStreamSynchronize(stream1);
    // float time_passed = 0;
    // cudaEventElapsedTime(&time_passed, start, stop);
    // cudaEventDestroy(start);
    // cudaEventDestroy(stop);
    
  }

}


static void BM_basic_pass_extracted_chain_reference_e20M(benchmark::State& state){
  using namespace prattsort::internal;
  using namespace prattsort_utility;
  constexpr int nelements = 20'000'000;
  std::vector<float> list(nelements);
  const int seed = 4243414;
  random_fill(list, seed, 20'000'000);

  auto list_on_device_uptr  = sync_copy_to_device(list);

  const int base_gap = static_cast<int>(std::pow(2.0,state.range(0)));
  
  auto generator = prattsort::RowwisePassGenerator((nelements+base_gap-1)/base_gap);
  std::vector<int> relative_gaps{};
  while(not generator.is_exhausted()){
    relative_gaps.insert(relative_gaps.begin(),generator.next());
  }
  state.counters["base_gap pow2"] = state.range(0);
  state.counters["base_gap pow3"] = 0;
  state.counters["number of gaps"] = relative_gaps.size();



  
  for(auto _: state){
    for(int igap = relative_gaps.size()-1; igap>=0  ;--igap ){
      prattsort::basic_sort_pass(list_on_device_uptr.get(),list.size(), base_gap*relative_gaps[igap]);
    }
    // float time_passed = 0;
    // cudaEventElapsedTime(&time_passed, start, stop);
    // cudaEventDestroy(start);
    // cudaEventDestroy(stop);
    
  }

}

//Plows
static void BM_basic_pass_plow_reference_e20M(benchmark::State& state){
  using namespace prattsort::internal;
  using namespace prattsort_utility;
  constexpr int nelements = 20'000'000;
  std::vector<float> list(nelements);
  const int seed = 4243414;
  random_fill(list, seed, 20'000'000);

  auto list_on_device_uptr  = sync_copy_to_device(list);

  const int base_gap = static_cast<int>(std::pow(2.0,state.range(0)));
  
  std::vector<int> relative_gaps{
    1,
      2,
      3,
      3*2,
      3*3,
      3*3*2,
      3*3*3,
      3*3*3*2
  };
  state.counters["base_gap pow2"] = state.range(0);
  state.counters["base_gap pow3"] = 0;
  state.counters["number of gaps"] = relative_gaps.size();



  
  for(auto _: state){
    for(int igap = relative_gaps.size()-1; igap>=0  ;--igap ){
      prattsort::basic_sort_pass(list_on_device_uptr.get(),list.size(), base_gap*relative_gaps[igap]);
    }
  }
  
}



static void BM_basic_pass_plow_blocked_e20M(benchmark::State& state){
  using namespace prattsort::internal;
  using namespace prattsort_utility;
  constexpr int nelements = 20'000'000;
  std::vector<float> list(nelements);
  const int seed = 4243414;
  random_fill(list, seed, 20'000'000);

  auto list_on_device_uptr  = sync_copy_to_device(list);

  const int base_gap = static_cast<int>(std::pow(2.0,state.range(0)));

  auto generator = prattsort::RowwisePassGenerator((nelements+base_gap-1)/base_gap);
  
  std::vector<int> relative_gaps{
    1,
      2,
      3,
      3*2,
      3*3,
      3*3*2,
      3*3*3,
      3*3*3*2
  };
  state.counters["base_gap pow2"] = state.range(0);
  state.counters["base_gap pow3"] = 0;
  state.counters["number of gaps"] = relative_gaps.size();

  auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);


  cudaStream_t stream1;
  cudaStreamCreate(&stream1);

  const int nchains_per_block = state.range(1) ;
  const int nthreads_per_chain = 32/nchains_per_block;
  const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block; 
  state.counters["nchains_per_block"] = nchains_per_block;
  state.counters["nthreads_per_chain"] = nthreads_per_chain;
  state.counters["blockDim.x"] = nblocks;
  state.counters["blockDim.y"] = 1;
  int chain_offset = 0;
  MacroTileSeries tile_series{};
  tile_series.first_tile_start = 0;
  tile_series.tile_size = nelements;
  tile_series.tile_skip = nelements;

  dim3 grid(nblocks);
  
  for(auto _: state){

    sort_plow_blocked_blocked_simple_configuration(
	stream1,
	list_on_device_uptr.get(),
	list.size(),
	base_gap,
	relative_gaps_on_device_uptr.get(),
	relative_gaps.data(),
	relative_gaps.size(),
	tile_series,
	chain_offset,
	nchains_per_block,
	nthreads_per_chain,
	grid
    );
    
    cudaStreamSynchronize(stream1);
  }
}

// Plows
BENCHMARK(BM_basic_pass_plow_reference_e20M)->ArgsProduct({
    benchmark::CreateDenseRange(0,16,2)
  });
BENCHMARK(BM_basic_pass_plow_blocked_e20M)->ArgsProduct({
    benchmark::CreateDenseRange(0,16,2),
    benchmark::CreateRange(1,32,2)
  });


// extracted chain 
BENCHMARK(BM_basic_pass_extracted_chain_reference_e20M)->ArgsProduct({
    benchmark::CreateDenseRange(16,19,1)
  });;

BENCHMARK(BM_stream_aware_extracted_chain_simple_configuration_e20M)->ArgsProduct({
    benchmark::CreateRange(1,32,2),
    benchmark::CreateDenseRange(16,19,1)
  });
BENCHMARK(BM_stream_aware_extracted_chain_tiled_block_e20M)->ArgsProduct({
    benchmark::CreateRange(1,32,2),
    benchmark::CreateDenseRange(16,19,1)
  });
BENCHMARK(BM_stream_aware_extracted_chain_galloping_kernel_e20M)->ArgsProduct({
    benchmark::CreateRange(1,32,2),
    benchmark::CreateDenseRange(16,19,1)
  });
BENCHMARK(BM_stream_aware_extracted_chain_tiled_block_with_galloping_kernel_e20M)->ArgsProduct({
    benchmark::CreateRange(1,32,2),
    benchmark::CreateDenseRange(16,19,1)
  });
