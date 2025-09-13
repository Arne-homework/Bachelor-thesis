#include <benchmark/benchmark.h>

#include <cassert>
#include <cmath>
#include <array>
#include <tuple>


#include <iostream>




#include "prattsort/stream_aware_sorter_implementation.hpp"
#include "prattsort/basic_sort.hpp"
#include "utility/fill_sort.hpp"

// depends on the architecture of the GPU
#define MAX_BUFFER_SIZE_BYTES (72*1024)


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



static void BM_plow_blocked_unbuffered_gaps_e20M(benchmark::State& state){
  using namespace prattsort::internal;
  using namespace prattsort::internal::unbuffered_gaps;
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
  state.counters["plow_footprint"] = plow_footprint(
      relative_gaps.data(),
      relative_gaps.size(),
      nthreads_per_chain
  );



  const int chain_offset = 0;
  MacroTileSeries tile_series{};
  tile_series.first_tile_start = 0;
  tile_series.tile_size = nelements ;
  tile_series.tile_skip = nelements;


  dim3 grid(nblocks,1);

  for(auto _: state){

    sort_plow_blocked_blocked(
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

static void BM_plow_convex_unbuffered_gaps_e20M(benchmark::State& state){
  using namespace prattsort::internal;
  using namespace prattsort::internal::unbuffered_gaps;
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


  const int negative_length = 1'000'000;

  const int plow_footprint =unbuffered_gaps::plow_footprint(
      relative_gaps.data(),
      relative_gaps.size(),
      nthreads_per_chain
  );
  state.counters["plow_footprint"] = plow_footprint ;

  int chain_offset = 0;
  MacroTileSeries tile_series{};
  tile_series.first_tile_start = negative_length;
  tile_series.tile_size = nelements - 2 * negative_length;
  tile_series.tile_skip = nelements;

  if (plow_footprint*base_gap >= negative_length){
    throw std::exception();
  }

  dim3 grid(nblocks);

  for(auto _: state){

    sort_plow_convex_convex(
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

static void BM_plow_combined_unbuffered_gaps_e20M(benchmark::State& state){
  using namespace prattsort::internal;
  using namespace prattsort::internal::unbuffered_gaps;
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
  const int base_gap_pow2 = state.range(0);
  const int base_gap_pow3 = state.range(1);
  const int nchains_per_block = state.range(2);
  const int nthreads_per_block = state.range(3);
  const int nmacro_tiles = state.range(4);

  const int nthreads_per_chain = nthreads_per_block/nchains_per_block;
  
  state.counters["base_gap pow2"] = base_gap_pow2;
  state.counters["base_gap pow3"] = base_gap_pow3;
  state.counters["nchains_per_block"] = nchains_per_block;
  state.counters["nthreads_per_block"] = nthreads_per_block;
  state.counters["nthreads_per_chain"] = nthreads_per_chain;
  state.counters["nmacro_tiles"] = nmacro_tiles ;
  state.counters["number of gaps"] = relative_gaps.size();

  auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);


  cudaStream_t stream1;
  cudaStreamCreate(&stream1);

  const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block;
  state.counters["nblocks"] = nblocks;


  const int plow_footprint =unbuffered_gaps::plow_footprint(
      relative_gaps.data(),
      relative_gaps.size(),
      nthreads_per_chain
  );

  state.counters["plow_footprint"] = plow_footprint ;


  assert(nmacro_tiles%2 == 1);

  const int nblocked_macro_tiles = (nmacro_tiles+1)/2;
  const int nconvex_macro_tiles = (nmacro_tiles-1)/2;
  
  constexpr int nelements_per_memory_transaction = 8; // we align every macro_tile to this many elements.

  const int macro_tile_length = (nelements/nmacro_tiles + nelements_per_memory_transaction -1)/nelements_per_memory_transaction*nelements_per_memory_transaction;
  if ( ( nmacro_tiles == 3 and plow_footprint*base_gap >= macro_tile_length)
       or ( nmacro_tiles > 3 and 2*plow_footprint*base_gap >= macro_tile_length)
       or (plow_footprint*base_gap >= nelements-(nmacro_tiles-1)*macro_tile_length) ){
    state.SkipWithError("tile becomes too small");
  }

  int chain_offset = 0;
  MacroTileSeries convex_tile_series{};
  convex_tile_series.first_tile_start = macro_tile_length;
  convex_tile_series.tile_size = macro_tile_length;
  convex_tile_series.tile_skip = 2*macro_tile_length;


  dim3 convex_grid(nblocks,nconvex_macro_tiles);

  MacroTileSeries blocked_tile_series{};
  blocked_tile_series.first_tile_start = 0;
  blocked_tile_series.tile_size = macro_tile_length;
  blocked_tile_series.tile_skip = macro_tile_length*2;


  dim3 blocked_grid(nblocks,nblocked_macro_tiles);


  for(auto _: state){
    if(nconvex_macro_tiles >0){
      sort_plow_convex_convex(
	  stream1,
	  list_on_device_uptr.get(),
	  list.size(),
	  base_gap,
	  relative_gaps_on_device_uptr.get(),
	  relative_gaps.data(),
	  relative_gaps.size(),
	  convex_tile_series,
	  chain_offset,
	  nchains_per_block,
	  nthreads_per_chain,
	  convex_grid
      );
    }
    sort_plow_blocked_blocked(
	stream1,
	list_on_device_uptr.get(),
	list.size(),
	base_gap,
	relative_gaps_on_device_uptr.get(),
	relative_gaps.data(),
	relative_gaps.size(),
	blocked_tile_series,
	chain_offset,
	nchains_per_block,
	nthreads_per_chain,
	blocked_grid
    );

    cudaStreamSynchronize(stream1);
  }
}



static void BM_plow_blocked_simple_configuration_e20M(benchmark::State& state){
  using namespace prattsort::internal;
  using namespace prattsort::internal::simple_configuration;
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
  state.counters["plow_footprint"] = determine_dynamic_plow_footprint(
      relative_gaps.data(),
      relative_gaps.size(),
      nthreads_per_chain
  );



  const int chain_offset = 0;
  MacroTileSeries tile_series{};
  tile_series.first_tile_start = 0;
  tile_series.tile_size = nelements ;
  tile_series.tile_skip = nelements;


  dim3 grid(nblocks,1);

  for(auto _: state){

    sort_plow_blocked_blocked(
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

static void BM_plow_convex_simple_configuration_e20M(benchmark::State& state){
  using namespace prattsort::internal;
  using namespace prattsort::internal::simple_configuration;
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


  const int negative_length = 1'000'000;

  const int plow_footprint =unbuffered_gaps::plow_footprint(
      relative_gaps.data(),
      relative_gaps.size(),
      nthreads_per_chain
  );
  state.counters["plow_footprint"] = plow_footprint ;

  int chain_offset = 0;
  MacroTileSeries tile_series{};
  tile_series.first_tile_start = negative_length;
  tile_series.tile_size = nelements - 2 * negative_length;
  tile_series.tile_skip = nelements;

  if (plow_footprint*base_gap >= negative_length){
    throw std::exception();
  }

  dim3 grid(nblocks);

  for(auto _: state){

    sort_plow_convex_convex(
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

static void BM_plow_combined_simple_configuration_e20M(benchmark::State& state){
  using namespace prattsort::internal;
  using namespace prattsort::internal::simple_configuration;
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
  const int base_gap_pow2 = state.range(0);
  const int base_gap_pow3 = state.range(1);
  const int nchains_per_block = state.range(2);
  const int nthreads_per_block = state.range(3);
  const int nmacro_tiles = state.range(4);

  const int nthreads_per_chain = nthreads_per_block/nchains_per_block;
  
  state.counters["base_gap pow2"] = base_gap_pow2;
  state.counters["base_gap pow3"] = base_gap_pow3;
  state.counters["nchains_per_block"] = nchains_per_block;
  state.counters["nthreads_per_block"] = nthreads_per_block;
  state.counters["nthreads_per_chain"] = nthreads_per_chain;
  state.counters["nmacro_tiles"] = nmacro_tiles ;
  state.counters["number of gaps"] = relative_gaps.size();

  auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);


  cudaStream_t stream1;
  cudaStreamCreate(&stream1);

  const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block;
  state.counters["nblocks"] = nblocks;


  const int plow_footprint =simple_configuration::determine_dynamic_plow_footprint(
      relative_gaps.data(),
      relative_gaps.size(),
      nthreads_per_chain
  );

  state.counters["plow_footprint"] = plow_footprint ;


  assert(nmacro_tiles%2 == 1);

  const int nblocked_macro_tiles = (nmacro_tiles+1)/2;
  const int nconvex_macro_tiles = (nmacro_tiles-1)/2;
  
  constexpr int nelements_per_memory_transaction = 8; // we align every macro_tile to this many elements.

  const int macro_tile_length = (nelements/nmacro_tiles + nelements_per_memory_transaction -1)/nelements_per_memory_transaction*nelements_per_memory_transaction;
  if ( ( nmacro_tiles == 3 and plow_footprint*base_gap >= macro_tile_length)
       or ( nmacro_tiles > 3 and 2*plow_footprint*base_gap >= macro_tile_length)
       or (plow_footprint*base_gap >= nelements-(nmacro_tiles-1)*macro_tile_length) ){
    state.SkipWithError("tile becomes too small");
  }

  int chain_offset = 0;
  MacroTileSeries convex_tile_series{};
  convex_tile_series.first_tile_start = macro_tile_length;
  convex_tile_series.tile_size = macro_tile_length;
  convex_tile_series.tile_skip = 2*macro_tile_length;


  dim3 convex_grid(nblocks,nconvex_macro_tiles);

  MacroTileSeries blocked_tile_series{};
  blocked_tile_series.first_tile_start = 0;
  blocked_tile_series.tile_size = macro_tile_length;
  blocked_tile_series.tile_skip = macro_tile_length*2;


  dim3 blocked_grid(nblocks,nblocked_macro_tiles);


  for(auto _: state){
    if(nconvex_macro_tiles >0){
      sort_plow_convex_convex(
	  stream1,
	  list_on_device_uptr.get(),
	  list.size(),
	  base_gap,
	  relative_gaps_on_device_uptr.get(),
	  relative_gaps.data(),
	  relative_gaps.size(),
	  convex_tile_series,
	  chain_offset,
	  nchains_per_block,
	  nthreads_per_chain,
	  convex_grid
      );
    }
    sort_plow_blocked_blocked(
	stream1,
	list_on_device_uptr.get(),
	list.size(),
	base_gap,
	relative_gaps_on_device_uptr.get(),
	relative_gaps.data(),
	relative_gaps.size(),
	blocked_tile_series,
	chain_offset,
	nchains_per_block,
	nthreads_per_chain,
	blocked_grid
    );

    cudaStreamSynchronize(stream1);
  }
}




static void BM_plow_blocked_galloping_kernels_e20M(benchmark::State& state){
  using namespace prattsort::internal;
  using namespace prattsort::internal::galloping_kernels;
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
  state.counters["plow_footprint"] = plow_footprint(
      relative_gaps.data(),
      relative_gaps.size(),
      nthreads_per_chain
  );



  const int chain_offset = 0;
  MacroTileSeries tile_series{};
  tile_series.first_tile_start = 0;
  tile_series.tile_size = nelements ;
  tile_series.tile_skip = nelements;


  dim3 grid(nblocks,1);

  for(auto _: state){

    sort_plow_blocked_blocked(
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

static void BM_plow_convex_galloping_kernels_e20M(benchmark::State& state){
  using namespace prattsort::internal;
  using namespace prattsort::internal::galloping_kernels;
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


  const int negative_length = 1'000'000;

  const int plow_footprint =unbuffered_gaps::plow_footprint(
      relative_gaps.data(),
      relative_gaps.size(),
      nthreads_per_chain
  );
  state.counters["plow_footprint"] = plow_footprint ;

  int chain_offset = 0;
  MacroTileSeries tile_series{};
  tile_series.first_tile_start = negative_length;
  tile_series.tile_size = nelements - 2 * negative_length;
  tile_series.tile_skip = nelements;

  if (plow_footprint*base_gap >= negative_length){
    throw std::exception();
  }

  dim3 grid(nblocks);

  for(auto _: state){

    sort_plow_convex_convex(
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

// requires 4 arguments
static void BM_plow_combined_galloping_kernels_e20M(benchmark::State& state){
  using namespace prattsort::internal;
  using namespace prattsort::internal::galloping_kernels;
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
  const int base_gap_pow2 = state.range(0);
  const int base_gap_pow3 = state.range(1);
  const int nchains_per_block = state.range(2);
  const int nthreads_per_block = state.range(3);
  const int nmacro_tiles = state.range(4);

  const int nthreads_per_chain = nthreads_per_block/nchains_per_block;
  
  state.counters["base_gap pow2"] = base_gap_pow2;
  state.counters["base_gap pow3"] = base_gap_pow3;
  state.counters["nchains_per_block"] = nchains_per_block;
  state.counters["nthreads_per_block"] = nthreads_per_block;
  state.counters["nthreads_per_chain"] = nthreads_per_chain;
  state.counters["nmacro_tiles"] = nmacro_tiles ;
  state.counters["number of gaps"] = relative_gaps.size();

  auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);


  cudaStream_t stream1;
  cudaStreamCreate(&stream1);

  const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block;
  state.counters["nblocks"] = nblocks;


  const int plow_footprint =galloping_kernels::plow_footprint(
      relative_gaps.data(),
      relative_gaps.size(),
      nthreads_per_chain
  );

  state.counters["plow_footprint"] = plow_footprint ;


  assert(nmacro_tiles%2 == 1);

  const int nblocked_macro_tiles = (nmacro_tiles+1)/2;
  const int nconvex_macro_tiles = (nmacro_tiles-1)/2;
  
  constexpr int nelements_per_memory_transaction = 8; // we align every macro_tile to this many elements.

  const int macro_tile_length = (nelements/nmacro_tiles + nelements_per_memory_transaction -1)/nelements_per_memory_transaction*nelements_per_memory_transaction;
  if ( ( nmacro_tiles == 3 and plow_footprint*base_gap >= macro_tile_length)
       or ( nmacro_tiles > 3 and 2*plow_footprint*base_gap >= macro_tile_length)
       or (plow_footprint*base_gap >= nelements-(nmacro_tiles-1)*macro_tile_length) ){
    state.SkipWithError("tile becomes too small");
  }

  int chain_offset = 0;
  MacroTileSeries convex_tile_series{};
  convex_tile_series.first_tile_start = macro_tile_length;
  convex_tile_series.tile_size = macro_tile_length;
  convex_tile_series.tile_skip = 2*macro_tile_length;


  dim3 convex_grid(nblocks,nconvex_macro_tiles);

  MacroTileSeries blocked_tile_series{};
  blocked_tile_series.first_tile_start = 0;
  blocked_tile_series.tile_size = macro_tile_length;
  blocked_tile_series.tile_skip = macro_tile_length*2;


  dim3 blocked_grid(nblocks,nblocked_macro_tiles);


  for(auto _: state){
    if(nconvex_macro_tiles >0){
      sort_plow_convex_convex(
	  stream1,
	  list_on_device_uptr.get(),
	  list.size(),
	  base_gap,
	  relative_gaps_on_device_uptr.get(),
	  relative_gaps.data(),
	  relative_gaps.size(),
	  convex_tile_series,
	  chain_offset,
	  nchains_per_block,
	  nthreads_per_chain,
	  convex_grid
      );
    }
    sort_plow_blocked_blocked(
	stream1,
	list_on_device_uptr.get(),
	list.size(),
	base_gap,
	relative_gaps_on_device_uptr.get(),
	relative_gaps.data(),
	relative_gaps.size(),
	blocked_tile_series,
	chain_offset,
	nchains_per_block,
	nthreads_per_chain,
	blocked_grid
    );

    cudaStreamSynchronize(stream1);
  }
}




static void BM_plow_blocked_broken_plow_e20M(benchmark::State& state){
  using namespace prattsort::internal;
  using namespace prattsort::internal::broken_plow;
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
  const int gap_skip = nthreads_per_chain;
  state.counters["nchains_per_block"] = nchains_per_block;
  state.counters["nthreads_per_chain"] = nthreads_per_chain;
  state.counters["blockDim.x"] = nblocks;
  state.counters["blockDim.y"] = 1;
  state.counters["gap_skip"] = gap_skip;
  state.counters["plow_footprint"] = determine_dynamic_plow_footprint(
      relative_gaps.data(),
      relative_gaps.size(),
      gap_skip,
      nthreads_per_chain
  );



  const int chain_offset = 0;
  MacroTileSeries tile_series{};
  tile_series.first_tile_start = 0;
  tile_series.tile_size = nelements ;
  tile_series.tile_skip = nelements;


  dim3 grid(nblocks,1);

  for(auto _: state){

    sort_plow_blocked_blocked(
	stream1,
	list_on_device_uptr.get(),
	list.size(),
	base_gap,
	relative_gaps_on_device_uptr.get(),
	relative_gaps.data(),
	relative_gaps.size(),
	gap_skip,
	tile_series,
	chain_offset,
	nchains_per_block,
	nthreads_per_chain,
	grid
    );

    cudaStreamSynchronize(stream1);
  }
}

static void BM_plow_convex_broken_plow_e20M(benchmark::State& state){
  using namespace prattsort::internal;
  using namespace prattsort::internal::broken_plow;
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
  const int gap_skip = nthreads_per_chain;
  state.counters["nchains_per_block"] = nchains_per_block;
  state.counters["nthreads_per_chain"] = nthreads_per_chain;
  state.counters["blockDim.x"] = nblocks;
  state.counters["blockDim.y"] = 1;
  state.counters["gap_skip"] = gap_skip;

  const int negative_length = 1'000'000;

  const int plow_footprint =determine_dynamic_plow_footprint(
      relative_gaps.data(),
      relative_gaps.size(),
      gap_skip,
      nthreads_per_chain
  );
  state.counters["plow_footprint"] = plow_footprint ;

  int chain_offset = 0;
  MacroTileSeries tile_series{};
  tile_series.first_tile_start = negative_length;
  tile_series.tile_size = nelements - 2 * negative_length;
  tile_series.tile_skip = nelements;

  if (determine_convex_overlap(
	  relative_gaps.data(),
	  relative_gaps.size(),
	  base_gap) >= negative_length){
    throw std::exception();
  }

  dim3 grid(nblocks);

  for(auto _: state){

    sort_plow_convex_convex(
	stream1,
	list_on_device_uptr.get(),
	list.size(),
	base_gap,
	relative_gaps_on_device_uptr.get(),
	relative_gaps.data(),
	relative_gaps.size(),
	gap_skip,
	tile_series,
	chain_offset,
	nchains_per_block,
	nthreads_per_chain,
	grid
    );

    cudaStreamSynchronize(stream1);
  }
}

static void BM_plow_combined_broken_plow_e20M(benchmark::State& state){
  using namespace prattsort::internal;
  using namespace prattsort::internal::broken_plow;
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
  const int base_gap_pow2 = state.range(0);
  const int base_gap_pow3 = state.range(1);
  const int nchains_per_block = state.range(2);
  const int nthreads_per_block = state.range(3);
  const int nmacro_tiles = state.range(4);

  const int nthreads_per_chain = nthreads_per_block/nchains_per_block;
  
  state.counters["base_gap pow2"] = base_gap_pow2;
  state.counters["base_gap pow3"] = base_gap_pow3;
  state.counters["nchains_per_block"] = nchains_per_block;
  state.counters["nthreads_per_block"] = nthreads_per_block;
  state.counters["nthreads_per_chain"] = nthreads_per_chain;
  state.counters["nmacro_tiles"] = nmacro_tiles ;
  state.counters["number of gaps"] = relative_gaps.size();

  auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);


  cudaStream_t stream1;
  cudaStreamCreate(&stream1);

  const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block;
  state.counters["nblocks"] = nblocks;
  const int gap_skip = nthreads_per_chain;


  const int plow_footprint =broken_plow::determine_dynamic_plow_footprint(
      relative_gaps.data(),
      relative_gaps.size(),
      gap_skip,
      nthreads_per_chain
  );

  state.counters["plow_footprint"] = plow_footprint ;


  assert(nmacro_tiles%2 == 1);

  const int nblocked_macro_tiles = (nmacro_tiles+1)/2;
  const int nconvex_macro_tiles = (nmacro_tiles-1)/2;
  
  constexpr int nelements_per_memory_transaction = 8; // we align every macro_tile to this many elements.

  const int macro_tile_length = (nelements/nmacro_tiles + nelements_per_memory_transaction -1)/nelements_per_memory_transaction*nelements_per_memory_transaction;
  if ( ( nmacro_tiles == 3 and plow_footprint*base_gap >= macro_tile_length)
       or ( nmacro_tiles > 3 and 2*plow_footprint*base_gap >= macro_tile_length)
       or (plow_footprint*base_gap >= nelements-(nmacro_tiles-1)*macro_tile_length) ){
    state.SkipWithError("tile becomes too small");
  }

  int chain_offset = 0;
  MacroTileSeries convex_tile_series{};
  convex_tile_series.first_tile_start = macro_tile_length;
  convex_tile_series.tile_size = macro_tile_length;
  convex_tile_series.tile_skip = 2*macro_tile_length;


  dim3 convex_grid(nblocks,nconvex_macro_tiles);

  MacroTileSeries blocked_tile_series{};
  blocked_tile_series.first_tile_start = 0;
  blocked_tile_series.tile_size = macro_tile_length;
  blocked_tile_series.tile_skip = macro_tile_length*2;


  dim3 blocked_grid(nblocks,nblocked_macro_tiles);

  for(auto _: state){
    if(nconvex_macro_tiles >0){
      sort_plow_convex_convex(
	  stream1,
	  list_on_device_uptr.get(),
	  list.size(),
	  base_gap,
	  relative_gaps_on_device_uptr.get(),
	  relative_gaps.data(),
	  relative_gaps.size(),
	  gap_skip,
	  convex_tile_series,
	  chain_offset,
	  nchains_per_block,
	  nthreads_per_chain,
	  convex_grid
      );
    }
    sort_plow_blocked_blocked(
	stream1,
	list_on_device_uptr.get(),
	list.size(),
	base_gap,
	relative_gaps_on_device_uptr.get(),
	relative_gaps.data(),
	relative_gaps.size(),
	gap_skip,
	blocked_tile_series,
	chain_offset,
	nchains_per_block,
	nthreads_per_chain,
	blocked_grid
    );

    cudaStreamSynchronize(stream1);
  }
}





static void BM_plow_blocked_lifted_gaps_e20M(benchmark::State& state){
  using namespace prattsort::internal;
  using namespace prattsort::internal::lifted_gaps;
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
  state.counters["plow_footprint"] = determine_dynamic_plow_footprint(
      relative_gaps.data(),
      relative_gaps.size(),
      nthreads_per_chain
  );



  const int chain_offset = 0;
  MacroTileSeries tile_series{};
  tile_series.first_tile_start = 0;
  tile_series.tile_size = nelements ;
  tile_series.tile_skip = nelements;


  dim3 grid(nblocks,1);

  for(auto _: state){

    sort_plow_blocked_blocked(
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

static void BM_plow_convex_lifted_gaps_e20M(benchmark::State& state){
  using namespace prattsort::internal;
  using namespace prattsort::internal::lifted_gaps;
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


  const int negative_length = 1'000'000;

  const int plow_footprint =unbuffered_gaps::plow_footprint(
      relative_gaps.data(),
      relative_gaps.size(),
      nthreads_per_chain
  );
  state.counters["plow_footprint"] = plow_footprint ;

  int chain_offset = 0;
  MacroTileSeries tile_series{};
  tile_series.first_tile_start = negative_length;
  tile_series.tile_size = nelements - 2 * negative_length;
  tile_series.tile_skip = nelements;

  if (plow_footprint*base_gap >= negative_length){
    throw std::exception();
  }

  dim3 grid(nblocks);

  for(auto _: state){

    sort_plow_convex_convex(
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


static void BM_plow_combined_lifted_gaps_e20M(benchmark::State& state){
  using namespace prattsort::internal;
  using namespace prattsort::internal::lifted_gaps;
  using namespace prattsort_utility;
  constexpr int nelements = 20'000'000;
  std::vector<float> list(nelements);
  const int seed = 4243414;
  random_fill(list, seed, 20'000'000);

  const int base_gap_pow2 = state.range(0);
  const int base_gap_pow3 = state.range(1);
  const int nchains_per_block = state.range(2);
  const int nthreads_per_block = state.range(3);
  const int nmacro_tiles = state.range(4);

  const int nthreads_per_chain = nthreads_per_block/nchains_per_block;

  const int base_gap = static_cast<int>(std::pow(2.0,state.range(base_gap_pow2))*std::pow(3.0,state.range(base_gap_pow3)));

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
  
  state.counters["base_gap pow2"] = base_gap_pow2;
  state.counters["base_gap pow3"] = base_gap_pow3;
  state.counters["nchains_per_block"] = nchains_per_block;
  state.counters["nthreads_per_block"] = nthreads_per_block;
  state.counters["nthreads_per_chain"] = nthreads_per_chain;
  state.counters["nmacro_tiles"] = nmacro_tiles ;
  state.counters["number of gaps"] = relative_gaps.size();

  auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);


  cudaStream_t stream1;
  cudaStreamCreate(&stream1);

  const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block;


  const int plow_footprint =lifted_gaps::determine_dynamic_plow_footprint(
      relative_gaps.data(),
      relative_gaps.size(),
      nthreads_per_chain
  );

  state.counters["plow_footprint"] = plow_footprint ;


  assert(nmacro_tiles%2 == 1);

  const int nblocked_macro_tiles = (nmacro_tiles+1)/2;
  const int nconvex_macro_tiles = (nmacro_tiles-1)/2;
  
  constexpr int nelements_per_memory_transaction = 8; // we align every macro_tile to this many elements.

  const int macro_tile_length = (nelements/nmacro_tiles + nelements_per_memory_transaction -1)/nelements_per_memory_transaction*nelements_per_memory_transaction;
  if ( ( nmacro_tiles == 3 and plow_footprint*base_gap >= macro_tile_length)
       or ( nmacro_tiles > 3 and 2*plow_footprint*base_gap >= macro_tile_length)
       or (plow_footprint*base_gap >= nelements-(nmacro_tiles-1)*macro_tile_length) ){
    state.SkipWithError("tile becomes too small");
  }

  int chain_offset = 0;
  MacroTileSeries convex_tile_series{};
  convex_tile_series.first_tile_start = macro_tile_length;
  convex_tile_series.tile_size = macro_tile_length;
  convex_tile_series.tile_skip = 2*macro_tile_length;


  dim3 convex_grid(nblocks,nconvex_macro_tiles);
  state.counters["nblocks_convex"] = nblocks*nconvex_macro_tiles;

  MacroTileSeries blocked_tile_series{};
  blocked_tile_series.first_tile_start = 0;
  blocked_tile_series.tile_size = macro_tile_length;
  blocked_tile_series.tile_skip = macro_tile_length*2;


  dim3 blocked_grid(nblocks,nblocked_macro_tiles);
  state.counters["nblocks_convex"] = nblocks*nblocked_macro_tiles;

  auto list_on_device_uptr  = sync_copy_to_device(list);

  for(auto _: state){
    if(nconvex_macro_tiles >0){
      sort_plow_convex_convex(
	  stream1,
	  list_on_device_uptr.get(),
	  list.size(),
	  base_gap,
	  relative_gaps_on_device_uptr.get(),
	  relative_gaps.data(),
	  relative_gaps.size(),
	  convex_tile_series,
	  chain_offset,
	  nchains_per_block,
	  nthreads_per_chain,
	  convex_grid
      );
    }
    sort_plow_blocked_blocked(
	stream1,
	list_on_device_uptr.get(),
	list.size(),
	base_gap,
	relative_gaps_on_device_uptr.get(),
	relative_gaps.data(),
	relative_gaps.size(),
	blocked_tile_series,
	chain_offset,
	nchains_per_block,
	nthreads_per_chain,
	blocked_grid
    );

    cudaStreamSynchronize(stream1);
  }
}





static void BM_plow_blocked_lifted_galloping_kernels_e20M(benchmark::State& state){
  using namespace prattsort::internal;
  using namespace prattsort::internal::lifted_galloping_kernels;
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
  state.counters["plow_footprint"] = determine_dynamic_plow_footprint(
      relative_gaps.data(),
      relative_gaps.size(),
      nthreads_per_chain
  );



  const int chain_offset = 0;
  MacroTileSeries tile_series{};
  tile_series.first_tile_start = 0;
  tile_series.tile_size = nelements ;
  tile_series.tile_skip = nelements;


  dim3 grid(nblocks,1);

  for(auto _: state){

    sort_plow_blocked_blocked(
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

static void BM_plow_convex_lifted_galloping_kernels_e20M(benchmark::State& state){
  using namespace prattsort::internal;
  using namespace prattsort::internal::lifted_galloping_kernels;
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


  const int negative_length = 1'000'000;

  const int plow_footprint =unbuffered_gaps::plow_footprint(
      relative_gaps.data(),
      relative_gaps.size(),
      nthreads_per_chain
  );
  state.counters["plow_footprint"] = plow_footprint ;

  int chain_offset = 0;
  MacroTileSeries tile_series{};
  tile_series.first_tile_start = negative_length;
  tile_series.tile_size = nelements - 2 * negative_length;
  tile_series.tile_skip = nelements;

  if (plow_footprint*base_gap >= negative_length){
    throw std::exception();
  }

  dim3 grid(nblocks);

  for(auto _: state){

    sort_plow_convex_convex(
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

static void BM_plow_combined_lifted_galloping_kernels_e20M(benchmark::State& state){
  using namespace prattsort::internal;
  using namespace prattsort::internal::lifted_galloping_kernels;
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
  state.counters["base_gap pow3"] = state.range(1);
  state.counters["number of gaps"] = relative_gaps.size();

  auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);


  cudaStream_t stream1;
  cudaStreamCreate(&stream1);

  const int nchains_per_block = state.range(2) ;
  const int nthreads_per_block = state.range(3) ;
  const int nthreads_per_chain = nthreads_per_block/nchains_per_block;
  const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block;
  state.counters["nchains_per_block"] = nchains_per_block;
  state.counters["nthreads_per_chain"] = nthreads_per_chain;
  state.counters["blockDim.x"] = nblocks;
  state.counters["blockDim.y"] = 1;


  const int plow_footprint =unbuffered_gaps::plow_footprint(
      relative_gaps.data(),
      relative_gaps.size(),
      nthreads_per_chain
  );

  const int total_buffer_size_bytes = calculate_total_buffer_size_bytes(
      relative_gaps.data(),
      relative_gaps.size(),
      nthreads_per_chain,
      nchains_per_block
  );


  state.counters["plow_footprint"] = plow_footprint ;
  state.counters["total_buffer_size"] = total_buffer_size_bytes;
  if(total_buffer_size_bytes>MAX_BUFFER_SIZE_BYTES){
    state.SkipWithError("not enough shared memory");
  }
  const int nmacro_tiles = state.range(4);

  assert(nmacro_tiles%2 == 1);

  constexpr int nelements_per_memory_transaction = 8;

  const int macro_tile_length = (nelements/nmacro_tiles + nelements_per_memory_transaction -1)/nelements_per_memory_transaction*nelements_per_memory_transaction;
  if ( ( nmacro_tiles == 3 and plow_footprint*base_gap >= macro_tile_length)
       or ( nmacro_tiles > 3 and 2*plow_footprint*base_gap >= macro_tile_length)
       or (plow_footprint*base_gap >= nelements-(nmacro_tiles-1)*macro_tile_length) ){
    state.SkipWithError("tile becomes too small");
  }

  int chain_offset = 0;
  MacroTileSeries convex_tile_series{};
  convex_tile_series.first_tile_start = macro_tile_length;
  convex_tile_series.tile_size = macro_tile_length;
  convex_tile_series.tile_skip = 2*macro_tile_length;


  dim3 convex_grid(nblocks,nmacro_tiles/2);

  MacroTileSeries blocked_tile_series{};
  blocked_tile_series.first_tile_start = 0;
  blocked_tile_series.tile_size = macro_tile_length;
  blocked_tile_series.tile_skip = macro_tile_length*2;


  dim3 blocked_grid(nblocks,nmacro_tiles/2+1);


  for(auto _: state){
    if(nmacro_tiles/2 >1){
      sort_plow_convex_convex(
	  stream1,
	  list_on_device_uptr.get(),
	  list.size(),
	  base_gap,
	  relative_gaps_on_device_uptr.get(),
	  relative_gaps.data(),
	  relative_gaps.size(),
	  convex_tile_series,
	  chain_offset,
	  nchains_per_block,
	  nthreads_per_chain,
	  convex_grid
      );
    }
    sort_plow_blocked_blocked(
	stream1,
	list_on_device_uptr.get(),
	list.size(),
	base_gap,
	relative_gaps_on_device_uptr.get(),
	relative_gaps.data(),
	relative_gaps.size(),
	blocked_tile_series,
	chain_offset,
	nchains_per_block,
	nthreads_per_chain,
	blocked_grid
    );

    cudaStreamSynchronize(stream1);
  }
}


static void BM_plow_blocked_interleaved_lifted_galloping_kernels_e20M(benchmark::State& state){
  using namespace prattsort::internal;
  using namespace prattsort::internal::interleaved_lifted_galloping_kernels;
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
  state.counters["plow_footprint"] = determine_dynamic_plow_footprint(
      relative_gaps.data(),
      relative_gaps.size(),
      nthreads_per_chain
  );



  const int chain_offset = 0;
  MacroTileSeries tile_series{};
  tile_series.first_tile_start = 0;
  tile_series.tile_size = nelements ;
  tile_series.tile_skip = nelements;


  dim3 grid(nblocks,1);

  for(auto _: state){

    sort_plow_blocked_blocked(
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

static void BM_plow_convex_interleaved_lifted_galloping_kernels_e20M(benchmark::State& state){
  using namespace prattsort::internal;
  using namespace prattsort::internal::interleaved_lifted_galloping_kernels;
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


  const int negative_length = 1'000'000;

  const int plow_footprint =unbuffered_gaps::plow_footprint(
      relative_gaps.data(),
      relative_gaps.size(),
      nthreads_per_chain
  );
  state.counters["plow_footprint"] = plow_footprint ;

  int chain_offset = 0;
  MacroTileSeries tile_series{};
  tile_series.first_tile_start = negative_length;
  tile_series.tile_size = nelements - 2 * negative_length;
  tile_series.tile_skip = nelements;

  if (plow_footprint*base_gap >= negative_length){
    throw std::exception();
  }

  dim3 grid(nblocks);

  for(auto _: state){

    sort_plow_convex_convex(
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

static void BM_plow_combined_interleaved_lifted_galloping_kernels_e20M(benchmark::State& state){
  using namespace prattsort::internal;
  using namespace prattsort::internal::interleaved_lifted_galloping_kernels;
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
  state.counters["base_gap pow3"] = state.range(1);
  state.counters["number of gaps"] = relative_gaps.size();

  auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);


  cudaStream_t stream1;
  cudaStreamCreate(&stream1);

  const int nchains_per_block = state.range(2) ;
  const int nthreads_per_block = state.range(3) ;
  const int nthreads_per_chain = nthreads_per_block/nchains_per_block;
  const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block;
  state.counters["nchains_per_block"] = nchains_per_block;
  state.counters["nthreads_per_chain"] = nthreads_per_chain;
  state.counters["blockDim.x"] = nblocks;
  state.counters["blockDim.y"] = 1;
  if ((nthreads_per_chain != 4 and  nthreads_per_chain!=8)
      or relative_gaps.size()!=8 ){
    state.SkipWithError("unprepared for these nthreads_per_chain or ngaps");
  } else {
    const int plow_footprint =unbuffered_gaps::plow_footprint(
	relative_gaps.data(),
	relative_gaps.size(),
	nthreads_per_chain
    );

    const int total_buffer_size_bytes = calculate_total_buffer_size_bytes(
	relative_gaps.data(),
	relative_gaps.size(),
	nthreads_per_chain,
	nchains_per_block
    );


    state.counters["plow_footprint"] = plow_footprint ;
    state.counters["total_buffer_size"] = total_buffer_size_bytes;
    if(total_buffer_size_bytes>MAX_BUFFER_SIZE_BYTES){
      state.SkipWithError("not enough shared memory");
    }
    const int nmacro_tiles = state.range(4);

    assert(nmacro_tiles%2 == 1);

    constexpr int nelements_per_memory_transaction = 8;

    const int macro_tile_length = (nelements/nmacro_tiles + nelements_per_memory_transaction -1)/nelements_per_memory_transaction*nelements_per_memory_transaction;
    if ( ( nmacro_tiles == 3 and plow_footprint*base_gap >= macro_tile_length)
	 or ( nmacro_tiles > 3 and 2*plow_footprint*base_gap >= macro_tile_length)
	 or (plow_footprint*base_gap >= nelements-(nmacro_tiles-1)*macro_tile_length) ){
      state.SkipWithError("tile becomes too small");
    }

    int chain_offset = 0;
    MacroTileSeries convex_tile_series{};
    convex_tile_series.first_tile_start = macro_tile_length;
    convex_tile_series.tile_size = macro_tile_length;
    convex_tile_series.tile_skip = 2*macro_tile_length;


    dim3 convex_grid(nblocks,nmacro_tiles/2);

    MacroTileSeries blocked_tile_series{};
    blocked_tile_series.first_tile_start = 0;
    blocked_tile_series.tile_size = macro_tile_length;
    blocked_tile_series.tile_skip = macro_tile_length*2;


    dim3 blocked_grid(nblocks,nmacro_tiles/2+1);


    for(auto _: state){
      if(nmacro_tiles/2 >1){
	sort_plow_convex_convex(
	    stream1,
	    list_on_device_uptr.get(),
	    list.size(),
	    base_gap,
	    relative_gaps_on_device_uptr.get(),
	    relative_gaps.data(),
	    relative_gaps.size(),
	    convex_tile_series,
	    chain_offset,
	    nchains_per_block,
	    nthreads_per_chain,
	    convex_grid
	);
      }
      sort_plow_blocked_blocked(
	  stream1,
	  list_on_device_uptr.get(),
	  list.size(),
	  base_gap,
	  relative_gaps_on_device_uptr.get(),
	  relative_gaps.data(),
	  relative_gaps.size(),
	  blocked_tile_series,
	  chain_offset,
	  nchains_per_block,
	  nthreads_per_chain,
	  blocked_grid
      );

      cudaStreamSynchronize(stream1);
    }
  }
}




static void BM_plow_blocked_async_interleaved_lifted_galloping_kernels_e20M(benchmark::State& state){
  using namespace prattsort::internal;
  using namespace prattsort::internal::async_interleaved_lifted_galloping_kernels;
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
  state.counters["plow_footprint"] = determine_dynamic_plow_footprint(
      relative_gaps.data(),
      relative_gaps.size(),
      nthreads_per_chain
  );



  const int chain_offset = 0;
  MacroTileSeries tile_series{};
  tile_series.first_tile_start = 0;
  tile_series.tile_size = nelements ;
  tile_series.tile_skip = nelements;


  dim3 grid(nblocks,1);

  for(auto _: state){

    sort_plow_blocked_blocked(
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

static void BM_plow_convex_async_interleaved_lifted_galloping_kernels_e20M(benchmark::State& state){
  using namespace prattsort::internal;
  using namespace prattsort::internal::async_interleaved_lifted_galloping_kernels;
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


  const int negative_length = 1'000'000;

  const int plow_footprint =unbuffered_gaps::plow_footprint(
      relative_gaps.data(),
      relative_gaps.size(),
      nthreads_per_chain
  );
  state.counters["plow_footprint"] = plow_footprint ;

  int chain_offset = 0;
  MacroTileSeries tile_series{};
  tile_series.first_tile_start = negative_length;
  tile_series.tile_size = nelements - 2 * negative_length;
  tile_series.tile_skip = nelements;

  if (plow_footprint*base_gap >= negative_length){
    throw std::exception();
  }

  dim3 grid(nblocks);

  for(auto _: state){

    sort_plow_convex_convex(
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

static void BM_plow_combined_async_interleaved_lifted_galloping_kernels_e20M(benchmark::State& state){
  using namespace prattsort::internal;
  using namespace prattsort::internal::async_interleaved_lifted_galloping_kernels;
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
  state.counters["base_gap pow3"] = state.range(1);
  state.counters["number of gaps"] = relative_gaps.size();

  auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);


  cudaStream_t stream1;
  cudaStreamCreate(&stream1);

  const int nchains_per_block = state.range(2) ;
  const int nthreads_per_block = state.range(3) ;
  const int nthreads_per_chain = nthreads_per_block/nchains_per_block;
  const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block;
  state.counters["nchains_per_block"] = nchains_per_block;
  state.counters["nthreads_per_chain"] = nthreads_per_chain;
  state.counters["blockDim.x"] = nblocks;
  state.counters["blockDim.y"] = 1;
  if ((nthreads_per_chain != 4 and  nthreads_per_chain!=8)
      or relative_gaps.size()!=8 ){
    state.SkipWithError("unprepared for these nthreads_per_chain or ngaps");
  } else {
    const int plow_footprint =unbuffered_gaps::plow_footprint(
	relative_gaps.data(),
	relative_gaps.size(),
	nthreads_per_chain
    );

    const int total_buffer_size_bytes = calculate_total_buffer_size_bytes(
	relative_gaps.data(),
	relative_gaps.size(),
	nthreads_per_chain,
	nchains_per_block
    );


    state.counters["plow_footprint"] = plow_footprint ;
    state.counters["total_buffer_size"] = total_buffer_size_bytes;
    if(total_buffer_size_bytes>MAX_BUFFER_SIZE_BYTES){
      state.SkipWithError("not enough shared memory");
    }
    const int nmacro_tiles = state.range(4);

    assert(nmacro_tiles%2 == 1);

    constexpr int nelements_per_memory_transaction = 8;

    const int macro_tile_length = (nelements/nmacro_tiles + nelements_per_memory_transaction -1)/nelements_per_memory_transaction*nelements_per_memory_transaction;
    if ( ( nmacro_tiles == 3 and plow_footprint*base_gap >= macro_tile_length)
	 or ( nmacro_tiles > 3 and 2*plow_footprint*base_gap >= macro_tile_length)
	 or (plow_footprint*base_gap >= nelements-(nmacro_tiles-1)*macro_tile_length) ){
      state.SkipWithError("tile becomes too small");
    }

    int chain_offset = 0;
    MacroTileSeries convex_tile_series{};
    convex_tile_series.first_tile_start = macro_tile_length;
    convex_tile_series.tile_size = macro_tile_length;
    convex_tile_series.tile_skip = 2*macro_tile_length;


    dim3 convex_grid(nblocks,nmacro_tiles/2);

    MacroTileSeries blocked_tile_series{};
    blocked_tile_series.first_tile_start = 0;
    blocked_tile_series.tile_size = macro_tile_length;
    blocked_tile_series.tile_skip = macro_tile_length*2;


    dim3 blocked_grid(nblocks,nmacro_tiles/2+1);


    for(auto _: state){
      if(nmacro_tiles/2 >1){
	sort_plow_convex_convex(
	    stream1,
	    list_on_device_uptr.get(),
	    list.size(),
	    base_gap,
	    relative_gaps_on_device_uptr.get(),
	    relative_gaps.data(),
	    relative_gaps.size(),
	    convex_tile_series,
	    chain_offset,
	    nchains_per_block,
	    nthreads_per_chain,
	    convex_grid
	);
      }
      sort_plow_blocked_blocked(
	  stream1,
	  list_on_device_uptr.get(),
	  list.size(),
	  base_gap,
	  relative_gaps_on_device_uptr.get(),
	  relative_gaps.data(),
	  relative_gaps.size(),
	  blocked_tile_series,
	  chain_offset,
	  nchains_per_block,
	  nthreads_per_chain,
	  blocked_grid
      );

      cudaStreamSynchronize(stream1);
    }
  }
}

using tuple_t = std::tuple<int,int, int>;

const static std::array<tuple_t, 17> raster{{
    {0,1001,4},
      {1,1001,4},
	{2,301,2},
	  {3,301,2},
	    {4,301,2},
	      {5,301,2},
		{6,301,2},
		  {7,301,2},
		    {8,41,2},
		      {9,41,2},
			{10,41,2},
			  {11,41,2},
			    {12,41,2},
			      {13,41,2},
				{14,11,2},
				  {15,11,2},
				    {16,11,2}
      }};


static void ArgumentsForCombinedPlow1(benchmark::internal::Benchmark* benchmark){
  for(const auto & control: raster){
    auto [pow2,maxval,step] = control;
    for(int nchains_per_block=1; nchains_per_block <= std::min<int>(32,std::pow(2.0,pow2)); nchains_per_block*=2){

      for(int nmacro_tiles = 1; nmacro_tiles<=maxval ; nmacro_tiles += step){
	benchmark->Args({pow2,nchains_per_block, nmacro_tiles});
      }
    }
  }
}

/** @brief also varies the number of threads per block
 *
 */
static void ArgumentsForCombinedPlow2(benchmark::internal::Benchmark* benchmark){
  using tuple_t = std::tuple<int,int, int>;
  constexpr int nelements = 20'000'000;
  constexpr int approx_plow_size = 3*3*3*3*2;
  const std::array<int, 2> nthreads_per_block_array = {{32,64}};
  const std::array<int, 6> nthreads_per_chain_array = {{1,2,4,8,16,32}};
  const int pow3 = 0;
  for(const auto & control: raster){
    auto [pow2,maxval,step] = control;
    for(int pow3=0; std::pow(2.0,pow2)*std::pow(3.0,pow3)*approx_plow_size <nelements ; ++pow3  ){
      for(const int nthreads_per_block: nthreads_per_block_array){

	for (const int nthreads_per_chain: nthreads_per_chain_array){
	  const int nchains_per_block = nthreads_per_block/nthreads_per_chain;
	  
	  if(nthreads_per_block%nthreads_per_chain!=0 // only needed when nthreads per_block is not 32 or 64
	     or nchains_per_block > std::pow(2.0,pow2)*std::pow(3.0,pow3)){
	    
	  } else {
	    for(int nmacro_tiles = 1; nmacro_tiles<=maxval ; nmacro_tiles += step){
	      benchmark->Args({pow2,pow3,nchains_per_block,nthreads_per_block,nmacro_tiles});
	    }
	  }
	}
      }
    }
  }
}


// Plows
BENCHMARK(BM_basic_pass_plow_reference_e20M)->ArgsProduct({
    benchmark::CreateDenseRange(0,16,2)
  });

BENCHMARK(BM_plow_blocked_unbuffered_gaps_e20M)->ArgsProduct({
    benchmark::CreateDenseRange(0,16,2),
    benchmark::CreateRange(1,32,2)
  });

BENCHMARK(BM_plow_convex_unbuffered_gaps_e20M)->ArgsProduct({
    benchmark::CreateDenseRange(0,10,2),
    benchmark::CreateRange(1,32,2)
  });

BENCHMARK(BM_plow_combined_unbuffered_gaps_e20M)->
Apply(ArgumentsForCombinedPlow2);



BENCHMARK(BM_plow_blocked_simple_configuration_e20M)->ArgsProduct({
    benchmark::CreateDenseRange(0,16,2),
    benchmark::CreateRange(1,32,2)
  });

BENCHMARK(BM_plow_convex_simple_configuration_e20M)->ArgsProduct({
    benchmark::CreateDenseRange(0,10,2),
    benchmark::CreateRange(1,32,2)
  });

BENCHMARK(BM_plow_combined_simple_configuration_e20M)->
Apply(ArgumentsForCombinedPlow2);



BENCHMARK(BM_plow_blocked_galloping_kernels_e20M)->ArgsProduct({
    benchmark::CreateDenseRange(0,16,2),
    benchmark::CreateRange(1,32,2)
  });

BENCHMARK(BM_plow_convex_galloping_kernels_e20M)->ArgsProduct({
    benchmark::CreateDenseRange(0,10,2),
    benchmark::CreateRange(1,32,2)
  });

BENCHMARK(BM_plow_combined_galloping_kernels_e20M)->
Apply(ArgumentsForCombinedPlow2);




BENCHMARK(BM_plow_blocked_broken_plow_e20M)->ArgsProduct({
    benchmark::CreateDenseRange(0,16,2),
    benchmark::CreateRange(1,32,2)
  });

BENCHMARK(BM_plow_convex_broken_plow_e20M)->ArgsProduct({
    benchmark::CreateDenseRange(0,10,2),
    benchmark::CreateRange(1,32,2)
  });

BENCHMARK(BM_plow_combined_broken_plow_e20M)->
Apply(ArgumentsForCombinedPlow2);


BENCHMARK(BM_plow_blocked_lifted_gaps_e20M)->ArgsProduct({
    benchmark::CreateDenseRange(0,16,2),
    benchmark::CreateRange(1,32,2)
  });

BENCHMARK(BM_plow_convex_lifted_gaps_e20M)->ArgsProduct({
    benchmark::CreateDenseRange(0,10,2),
    benchmark::CreateRange(1,32,2)
  });

BENCHMARK(BM_plow_combined_lifted_gaps_e20M)->
Apply(ArgumentsForCombinedPlow2);


BENCHMARK(BM_plow_blocked_lifted_galloping_kernels_e20M)->ArgsProduct({
    benchmark::CreateDenseRange(0,16,2),
    benchmark::CreateRange(1,32,2)
  });

BENCHMARK(BM_plow_convex_lifted_galloping_kernels_e20M)->ArgsProduct({
    benchmark::CreateDenseRange(0,10,2),
    benchmark::CreateRange(1,32,2)
  });

BENCHMARK(BM_plow_combined_lifted_galloping_kernels_e20M)->
Apply(ArgumentsForCombinedPlow2);


BENCHMARK(BM_plow_blocked_interleaved_lifted_galloping_kernels_e20M)->ArgsProduct({
    benchmark::CreateDenseRange(0,16,2),
    benchmark::CreateRange(1,32,2)
  });

BENCHMARK(BM_plow_convex_interleaved_lifted_galloping_kernels_e20M)->ArgsProduct({
    benchmark::CreateDenseRange(0,10,2),
    benchmark::CreateRange(1,32,2)
  });

BENCHMARK(BM_plow_combined_interleaved_lifted_galloping_kernels_e20M)->
Apply(ArgumentsForCombinedPlow2);


BENCHMARK(BM_plow_blocked_async_interleaved_lifted_galloping_kernels_e20M)->ArgsProduct({
    benchmark::CreateDenseRange(0,16,2),
    benchmark::CreateRange(1,32,2)
  });

BENCHMARK(BM_plow_convex_async_interleaved_lifted_galloping_kernels_e20M)->ArgsProduct({
    benchmark::CreateDenseRange(0,10,2),
    benchmark::CreateRange(1,32,2)
  });

BENCHMARK(BM_plow_combined_async_interleaved_lifted_galloping_kernels_e20M)->
Apply(ArgumentsForCombinedPlow2);
