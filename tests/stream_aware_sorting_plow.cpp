#include <cmath>
#include <cassert>

#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include<cuda_runtime.h>


#include "prattsort/stream_aware_sorter_implementation.hpp"
#include "prattsort/basic_sort.hpp"

#include "utility/fill_sort.hpp"



TEST_CASE("testing steam aware plow with blocked blocked ends ","[stream_aware][e1000][plow][simple_config][blocked_blocked]"){
  using namespace prattsort::internal;
  using namespace prattsort_utility;
  constexpr int nelements = 1'000;
  std::vector<float> list(nelements);
  const int seed = GENERATE(4243414);
  CAPTURE(seed);
  random_fill(list, seed, 1000);

  constexpr int base_gap = 8;

  nsort_macro_tile(list.data(), list.size(),base_gap*4,base_gap*4);
  nsort_macro_tile(list.data(), list.size(),base_gap*9,base_gap*9);

  std::vector<float> list_copy(list);
  auto list_on_device_uptr  = sync_copy_to_device(list);


  const std::vector<int> relative_gaps{
    1,
    2,
    3,
    3*2
  };

  SECTION("(32;1) blocked blocked"){
    auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);

    cudaStream_t stream1;
    cudaStreamCreate(&stream1);

    const int chain_offset = 0;
    const int nchains_per_block = 32 ;
    const int nthreads_per_block = 1;
    const int nthreads_per_chain = 1;
    const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block; 
    MacroTileSeries tile_series;
    tile_series.first_tile_start=0;
    tile_series.tile_size=nelements;
    tile_series.tile_skip=nelements;

    dim3 grid(nblocks);
    sort_plow_blocked_blocked_simple_configuration(
      stream1,
      list_on_device_uptr.get(),
      nelements,
      base_gap,
      relative_gaps_on_device_uptr.get(),
      relative_gaps.data(),
      relative_gaps.size(),
      tile_series,
      chain_offset,
      nchains_per_block,
      nthreads_per_block,
      grid
    );


    nsort_macro_tile(list_copy.data(), list_copy.size(),base_gap,base_gap);

    cudaStreamSynchronize(stream1);
    sync_copy_from_device(list_on_device_uptr,list);

    for(int ielement=0; ielement<list.size() ; ielement++){
      CAPTURE(ielement);
      CHECK(list[ielement]==list_copy[ielement]);
    }
  }

  SECTION("(16;2) blocked blocked"){
    auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);

    cudaStream_t stream1;
    cudaStreamCreate(&stream1);

    const int chain_offset = 0;
    const int nchains_per_block = 16 ;
    const int nthreads_per_chain = 2;
    const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block; 
    MacroTileSeries tile_series;
    tile_series.first_tile_start=0;
    tile_series.tile_size=nelements;
    tile_series.tile_skip=nelements;

    dim3 grid(nblocks);
    sort_plow_blocked_blocked_simple_configuration(
      stream1,
      list_on_device_uptr.get(),
      nelements,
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


    nsort_macro_tile(list_copy.data(), list_copy.size(),base_gap,base_gap);

    cudaStreamSynchronize(stream1);
    sync_copy_from_device(list_on_device_uptr,list);

    for(int ielement=0; ielement<list.size() ; ielement++){
      CAPTURE(ielement);
      CHECK(list[ielement]==list_copy[ielement]);
    }
  }

  SECTION("(8;4) blocked blocked"){
    auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);

    cudaStream_t stream1;
    cudaStreamCreate(&stream1);

    const int chain_offset = 0;
    const int nchains_per_block = 8 ;
    const int nthreads_per_chain = 4;
    const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block; 
    MacroTileSeries tile_series;
    tile_series.first_tile_start=0;
    tile_series.tile_size=nelements;
    tile_series.tile_skip=nelements;

    dim3 grid(nblocks);
    sort_plow_blocked_blocked_simple_configuration(
      stream1,
      list_on_device_uptr.get(),
      nelements,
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


    nsort_macro_tile(list_copy.data(), list_copy.size(),base_gap,base_gap);

    cudaStreamSynchronize(stream1);
    sync_copy_from_device(list_on_device_uptr,list);

    for(int ielement=0; ielement<list.size() ; ielement++){
      CAPTURE(ielement);
      CHECK(list[ielement]==list_copy[ielement]);
    }
  }

  SECTION("(4;8) blocked blocked"){
    auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);

    cudaStream_t stream1;
    cudaStreamCreate(&stream1);

    const int chain_offset = 0;
    const int nchains_per_block = 4 ;
    const int nthreads_per_chain = 8;
    const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block; 
    MacroTileSeries tile_series;
    tile_series.first_tile_start=0;
    tile_series.tile_size=nelements;
    tile_series.tile_skip=nelements;

    dim3 grid(nblocks);
    sort_plow_blocked_blocked_simple_configuration(
      stream1,
      list_on_device_uptr.get(),
      nelements,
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


    nsort_macro_tile(list_copy.data(), list_copy.size(),base_gap,base_gap);

    cudaStreamSynchronize(stream1);
    sync_copy_from_device(list_on_device_uptr,list);

    for(int ielement=0; ielement<list.size() ; ielement++){
      CAPTURE(ielement);
      CHECK(list[ielement]==list_copy[ielement]);
    }
  }

  SECTION("(2;16) blocked blocked"){
    auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);

    cudaStream_t stream1;
    cudaStreamCreate(&stream1);

    const int chain_offset = 0;
    const int nchains_per_block = 2 ;
    const int nthreads_per_chain = 16;
    const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block; 
    MacroTileSeries tile_series;
    tile_series.first_tile_start=0;
    tile_series.tile_size=nelements;
    tile_series.tile_skip=nelements;

    dim3 grid(nblocks);
    sort_plow_blocked_blocked_simple_configuration(
      stream1,
      list_on_device_uptr.get(),
      nelements,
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


    nsort_macro_tile(list_copy.data(), list_copy.size(),base_gap,base_gap);

    cudaStreamSynchronize(stream1);
    sync_copy_from_device(list_on_device_uptr,list);

    for(int ielement=0; ielement<list.size() ; ielement++){
      CAPTURE(ielement);
      CHECK(list[ielement]==list_copy[ielement]);
    }
  }
      
  SECTION("(1;32) blocked blocked"){
    auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);

    cudaStream_t stream1;
    cudaStreamCreate(&stream1);

    const int chain_offset = 0;
    const int nchains_per_block = 1 ;
    const int nthreads_per_chain = 32;
    const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block; 
    MacroTileSeries tile_series;
    tile_series.first_tile_start=0;
    tile_series.tile_size=nelements;
    tile_series.tile_skip=nelements;

    dim3 grid(nblocks);
    sort_plow_blocked_blocked_simple_configuration(
      stream1,
      list_on_device_uptr.get(),
      nelements,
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


    nsort_macro_tile(list_copy.data(), list_copy.size(),base_gap,base_gap);

    cudaStreamSynchronize(stream1);
    sync_copy_from_device(list_on_device_uptr,list);

    for(int ielement=0; ielement<list.size() ; ielement++){
      CAPTURE(ielement);
      CHECK(list[ielement]==list_copy[ielement]);
    }
  }

}


TEST_CASE("testing steam aware plow with convex convex ends","[stream_aware][e1000][plow][simple_config][convex_convex]"){
  using namespace prattsort::internal;
  using namespace prattsort_utility;
  constexpr int nelements = 1'000;
  std::vector<float> list(nelements);
  const int seed = GENERATE(4243414);
  CAPTURE(seed);
  random_fill(list, seed, 1000);

  constexpr int base_gap = 8;

  nsort_macro_tile(list.data(), list.size(),base_gap*4,base_gap*4);
  nsort_macro_tile(list.data(), list.size(),base_gap*9,base_gap*9);

  std::vector<float> list_copy(list);
  auto list_on_device_uptr  = sync_copy_to_device(list);


  const std::vector<int> relative_gaps{
    1,
    2,
    3,
    3*2
  };

  SECTION("(8;1) convex convex"){
    auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);

    cudaStream_t stream1;
    cudaStreamCreate(&stream1);

    const int chain_offset = 0;
    const int nchains_per_block = 8 ;
    const int nthreads_per_chain = 1;
    const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block; 
    MacroTileSeries tile_series;
    tile_series.first_tile_start=200;
    tile_series.tile_size=nelements-400;
    tile_series.tile_skip=nelements;

    dim3 grid(nblocks);
    sort_plow_convex_convex_simple_configuration(
      stream1,
      list_on_device_uptr.get(),
      nelements,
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


    nsort_macro_tile(list_copy.data()+200-(1+2+3+2*3)*base_gap,
		     list_copy.size()-400+(1+2+3+2*3)*base_gap*2,
		     base_gap*2*3,
		     base_gap*2*3);
    nsort_macro_tile(list_copy.data()+200-(1+2+3)*base_gap,
		     list_copy.size()-400+(1+2+3)*base_gap*2,
		     base_gap*3,
		     base_gap*3);
    nsort_macro_tile(list_copy.data()+200-(1+2)*base_gap,
		     list_copy.size()-400+(1+2)*base_gap*2,
		     base_gap*2,
		     base_gap*2);
    nsort_macro_tile(list_copy.data()+200-1*base_gap,
		     list_copy.size()-400+1*base_gap*2,
		     base_gap,
		     base_gap);

    cudaStreamSynchronize(stream1);
    sync_copy_from_device(list_on_device_uptr,list);

    for(int ielement=0; ielement<list.size() ; ielement++){
      CAPTURE(ielement);
      CHECK(list[ielement]==list_copy[ielement]);
    }
  }

  SECTION("(8;2) convex convex"){
    auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);

    cudaStream_t stream1;
    cudaStreamCreate(&stream1);

    const int chain_offset = 0;
    const int nchains_per_block = 8 ;
    const int nthreads_per_chain = 2;
    const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block; 
    MacroTileSeries tile_series;
    tile_series.first_tile_start=200;
    tile_series.tile_size=nelements-400;
    tile_series.tile_skip=nelements;

    dim3 grid(nblocks);
    sort_plow_convex_convex_simple_configuration(
      stream1,
      list_on_device_uptr.get(),
      nelements,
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


    nsort_macro_tile(list_copy.data()+200-(1+2+3+2*3)*base_gap,
		     list_copy.size()-400+(1+2+3+2*3)*base_gap*2,
		     base_gap*2*3,
		     base_gap*2*3);
    nsort_macro_tile(list_copy.data()+200-(1+2+3)*base_gap,
		     list_copy.size()-400+(1+2+3)*base_gap*2,
		     base_gap*3,
		     base_gap*3);
    nsort_macro_tile(list_copy.data()+200-(1+2)*base_gap,
		     list_copy.size()-400+(1+2)*base_gap*2,
		     base_gap*2,
		     base_gap*2);
    nsort_macro_tile(list_copy.data()+200-1*base_gap,
		     list_copy.size()-400+1*base_gap*2,
		     base_gap,
		     base_gap);

    cudaStreamSynchronize(stream1);
    sync_copy_from_device(list_on_device_uptr,list);

    for(int ielement=0; ielement<list.size() ; ielement++){
      CAPTURE(ielement);
      CHECK(list[ielement]==list_copy[ielement]);
    }
  }

  SECTION("(8;4) convex convex"){
    auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);

    cudaStream_t stream1;
    cudaStreamCreate(&stream1);

    const int chain_offset = 0;
    const int nchains_per_block = 8 ;
    const int nthreads_per_chain = 4;
    const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block; 
    MacroTileSeries tile_series;
    tile_series.first_tile_start=200;
    tile_series.tile_size=nelements-400;
    tile_series.tile_skip=nelements;

    dim3 grid(nblocks);
    sort_plow_convex_convex_simple_configuration(
      stream1,
      list_on_device_uptr.get(),
      nelements,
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


    nsort_macro_tile(list_copy.data()+200-(1+2+3+2*3)*base_gap,
		     list_copy.size()-400+(1+2+3+2*3)*base_gap*2,
		     base_gap*2*3,
		     base_gap*2*3);
    nsort_macro_tile(list_copy.data()+200-(1+2+3)*base_gap,
		     list_copy.size()-400+(1+2+3)*base_gap*2,
		     base_gap*3,
		     base_gap*3);
    nsort_macro_tile(list_copy.data()+200-(1+2)*base_gap,
		     list_copy.size()-400+(1+2)*base_gap*2,
		     base_gap*2,
		     base_gap*2);
    nsort_macro_tile(list_copy.data()+200-1*base_gap,
		     list_copy.size()-400+1*base_gap*2,
		     base_gap,
		     base_gap);

    cudaStreamSynchronize(stream1);
    sync_copy_from_device(list_on_device_uptr,list);

    for(int ielement=0; ielement<list.size() ; ielement++){
      CAPTURE(ielement);
      CHECK(list[ielement]==list_copy[ielement]);
    }
  }

  SECTION("(4;8) convex convex"){
    auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);

    cudaStream_t stream1;
    cudaStreamCreate(&stream1);

    const int chain_offset = 0;
    const int nchains_per_block = 4 ;
    const int nthreads_per_chain = 8;
    const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block; 
    MacroTileSeries tile_series;
    tile_series.first_tile_start=200;
    tile_series.tile_size=nelements-400;
    tile_series.tile_skip=nelements;

    dim3 grid(nblocks);
    sort_plow_convex_convex_simple_configuration(
      stream1,
      list_on_device_uptr.get(),
      nelements,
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


    nsort_macro_tile(list_copy.data()+200-(1+2+3+2*3)*base_gap,
		     list_copy.size()-400+(1+2+3+2*3)*base_gap*2,
		     base_gap*2*3,
		     base_gap*2*3);
    nsort_macro_tile(list_copy.data()+200-(1+2+3)*base_gap,
		     list_copy.size()-400+(1+2+3)*base_gap*2,
		     base_gap*3,
		     base_gap*3);
    nsort_macro_tile(list_copy.data()+200-(1+2)*base_gap,
		     list_copy.size()-400+(1+2)*base_gap*2,
		     base_gap*2,
		     base_gap*2);
    nsort_macro_tile(list_copy.data()+200-1*base_gap,
		     list_copy.size()-400+1*base_gap*2,
		     base_gap,
		     base_gap);

    cudaStreamSynchronize(stream1);
    sync_copy_from_device(list_on_device_uptr,list);

    for(int ielement=0; ielement<list.size() ; ielement++){
      CAPTURE(ielement);
      CHECK(list[ielement]==list_copy[ielement]);
    }
  }

  SECTION("(2;16) convex convex"){
    auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);

    cudaStream_t stream1;
    cudaStreamCreate(&stream1);

    const int chain_offset = 0;
    const int nchains_per_block = 2 ;
    const int nthreads_per_chain = 16;
    const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block; 
    MacroTileSeries tile_series;
    tile_series.first_tile_start=200;
    tile_series.tile_size=nelements-400;
    tile_series.tile_skip=nelements;

    dim3 grid(nblocks);
    sort_plow_convex_convex_simple_configuration(
      stream1,
      list_on_device_uptr.get(),
      nelements,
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


    nsort_macro_tile(list_copy.data()+200-(1+2+3+2*3)*base_gap,
		     list_copy.size()-400+(1+2+3+2*3)*base_gap*2,
		     base_gap*2*3,
		     base_gap*2*3);
    nsort_macro_tile(list_copy.data()+200-(1+2+3)*base_gap,
		     list_copy.size()-400+(1+2+3)*base_gap*2,
		     base_gap*3,
		     base_gap*3);
    nsort_macro_tile(list_copy.data()+200-(1+2)*base_gap,
		     list_copy.size()-400+(1+2)*base_gap*2,
		     base_gap*2,
		     base_gap*2);
    nsort_macro_tile(list_copy.data()+200-1*base_gap,
		     list_copy.size()-400+1*base_gap*2,
		     base_gap,
		     base_gap);

    cudaStreamSynchronize(stream1);
    sync_copy_from_device(list_on_device_uptr,list);

    for(int ielement=0; ielement<list.size() ; ielement++){
      CAPTURE(ielement);
      CHECK(list[ielement]==list_copy[ielement]);
    }
  }
	
  SECTION("(1;32) convex convex"){
    auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);

    cudaStream_t stream1;
    cudaStreamCreate(&stream1);

    const int chain_offset = 0;
    const int nchains_per_block = 1 ;
    const int nthreads_per_chain = 32;
    const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block; 
    MacroTileSeries tile_series;
    tile_series.first_tile_start=200;
    tile_series.tile_size=nelements-400;
    tile_series.tile_skip=nelements;

    dim3 grid(nblocks);
    sort_plow_convex_convex_simple_configuration(
      stream1,
      list_on_device_uptr.get(),
      nelements,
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


    nsort_macro_tile(list_copy.data()+200-(1+2+3+2*3)*base_gap,
		     list_copy.size()-400+(1+2+3+2*3)*base_gap*2,
		     base_gap*2*3,
		     base_gap*2*3);
    nsort_macro_tile(list_copy.data()+200-(1+2+3)*base_gap,
		     list_copy.size()-400+(1+2+3)*base_gap*2,
		     base_gap*3,
		     base_gap*3);
    nsort_macro_tile(list_copy.data()+200-(1+2)*base_gap,
		     list_copy.size()-400+(1+2)*base_gap*2,
		     base_gap*2,
		     base_gap*2);
    nsort_macro_tile(list_copy.data()+200-1*base_gap,
		     list_copy.size()-400+1*base_gap*2,
		     base_gap,
		     base_gap);

    cudaStreamSynchronize(stream1);
    sync_copy_from_device(list_on_device_uptr,list);

    for(int ielement=0; ielement<list.size() ; ielement++){
      CAPTURE(ielement);
      CHECK(list[ielement]==list_copy[ielement]);
    }
  }

}


TEST_CASE("testing steam aware plow combined","[stream_aware][e1000][plow][simple_config][combined]"){
  using namespace prattsort::internal;
  using namespace prattsort_utility;
  constexpr int nelements = 1'000;
  std::vector<float> list(nelements);
  const int seed = GENERATE(4243414);
  CAPTURE(seed);
  random_fill(list, seed, 1000);

  constexpr int base_gap = 8;

  nsort_macro_tile(list.data(), list.size(),base_gap*4,base_gap*4);
  nsort_macro_tile(list.data(), list.size(),base_gap*9,base_gap*9);

  std::vector<float> list_copy(list);
  auto list_on_device_uptr  = sync_copy_to_device(list);


  const std::vector<int> relative_gaps{
    1,
    2,
    3,
    3*2
  };

  SECTION("(32;1)"){
    auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);

    cudaStream_t stream1;
    cudaStreamCreate(&stream1);

    const int chain_offset = 0;
    const int nchains_per_block = 32 ;
    const int nthreads_per_chain = 1;
    {
      const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block; 
      MacroTileSeries tile_series;
      tile_series.first_tile_start=200;
      tile_series.tile_size=nelements-400;
      tile_series.tile_skip=nelements;
      
      dim3 grid(nblocks,1);
      sort_plow_convex_convex_simple_configuration(
	  stream1,
	  list_on_device_uptr.get(),
	  nelements,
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

    }

    {
      const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block; 
      MacroTileSeries tile_series;
      tile_series.first_tile_start=0;
      tile_series.tile_size=200;
      tile_series.tile_skip=800;
      
      dim3 grid(nblocks,2);
      sort_plow_blocked_blocked_simple_configuration(
	  stream1,
	  list_on_device_uptr.get(),
	  nelements,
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

    }

    
    nsort_macro_tile(list_copy.data(),
		     list_copy.size(),
		     base_gap,
		     base_gap);
    
    cudaStreamSynchronize(stream1);
    sync_copy_from_device(list_on_device_uptr,list);

    for(int ielement=0; ielement<list.size() ; ielement++){
      CAPTURE(ielement);
      CHECK(list[ielement]==list_copy[ielement]);
    }
  }

  SECTION("(16;2)"){
    auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);

    cudaStream_t stream1;
    cudaStreamCreate(&stream1);

    const int chain_offset = 0;
    const int nchains_per_block = 16 ;
    const int nthreads_per_chain = 2;
    {
      const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block; 
      MacroTileSeries tile_series;
      tile_series.first_tile_start=200;
      tile_series.tile_size=nelements-400;
      tile_series.tile_skip=nelements;
      
      dim3 grid(nblocks,1);
      sort_plow_convex_convex_simple_configuration(
	  stream1,
	  list_on_device_uptr.get(),
	  nelements,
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

    }

    {
      const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block; 
      MacroTileSeries tile_series;
      tile_series.first_tile_start=0;
      tile_series.tile_size=200;
      tile_series.tile_skip=800;
      
      dim3 grid(nblocks,2);
      sort_plow_blocked_blocked_simple_configuration(
	  stream1,
	  list_on_device_uptr.get(),
	  nelements,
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

    }

    
    nsort_macro_tile(list_copy.data(),
		     list_copy.size(),
		     base_gap,
		     base_gap);
    
    cudaStreamSynchronize(stream1);
    sync_copy_from_device(list_on_device_uptr,list);

    for(int ielement=0; ielement<list.size() ; ielement++){
      CAPTURE(ielement);
      CHECK(list[ielement]==list_copy[ielement]);
    }
  }

  SECTION("(8;4)"){
    auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);

    cudaStream_t stream1;
    cudaStreamCreate(&stream1);

    const int chain_offset = 0;
    const int nchains_per_block = 8 ;
    const int nthreads_per_chain = 4;
    {
      const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block; 
      MacroTileSeries tile_series;
      tile_series.first_tile_start=200;
      tile_series.tile_size=nelements-400;
      tile_series.tile_skip=nelements;
      
      dim3 grid(nblocks,1);
      sort_plow_convex_convex_simple_configuration(
	  stream1,
	  list_on_device_uptr.get(),
	  nelements,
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

    }

    {
      const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block; 
      MacroTileSeries tile_series;
      tile_series.first_tile_start=0;
      tile_series.tile_size=200;
      tile_series.tile_skip=800;
      
      dim3 grid(nblocks,2);
      sort_plow_blocked_blocked_simple_configuration(
	  stream1,
	  list_on_device_uptr.get(),
	  nelements,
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

    }

    
    nsort_macro_tile(list_copy.data(),
		     list_copy.size(),
		     base_gap,
		     base_gap);
    
    cudaStreamSynchronize(stream1);
    sync_copy_from_device(list_on_device_uptr,list);

    for(int ielement=0; ielement<list.size() ; ielement++){
      CAPTURE(ielement);
      CHECK(list[ielement]==list_copy[ielement]);
    }
  }

  SECTION("(4;8)"){
    auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);

    cudaStream_t stream1;
    cudaStreamCreate(&stream1);

    const int chain_offset = 0;
    const int nchains_per_block = 4 ;
    const int nthreads_per_chain = 8;
    {
      const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block; 
      MacroTileSeries tile_series;
      tile_series.first_tile_start=200;
      tile_series.tile_size=nelements-400;
      tile_series.tile_skip=nelements;
      
      dim3 grid(nblocks,1);
      sort_plow_convex_convex_simple_configuration(
	  stream1,
	  list_on_device_uptr.get(),
	  nelements,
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

    }

    {
      const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block; 
      MacroTileSeries tile_series;
      tile_series.first_tile_start=0;
      tile_series.tile_size=200;
      tile_series.tile_skip=800;
      
      dim3 grid(nblocks,2);
      sort_plow_blocked_blocked_simple_configuration(
	  stream1,
	  list_on_device_uptr.get(),
	  nelements,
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

    }

    
    nsort_macro_tile(list_copy.data(),
		     list_copy.size(),
		     base_gap,
		     base_gap);
    
    cudaStreamSynchronize(stream1);
    sync_copy_from_device(list_on_device_uptr,list);

    for(int ielement=0; ielement<list.size() ; ielement++){
      CAPTURE(ielement);
      CHECK(list[ielement]==list_copy[ielement]);
    }
  }

  SECTION("(2;16)"){
    auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);

    cudaStream_t stream1;
    cudaStreamCreate(&stream1);

    const int chain_offset = 0;
    const int nchains_per_block = 2 ;
    const int nthreads_per_chain = 16;
    {
      const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block; 
      MacroTileSeries tile_series;
      tile_series.first_tile_start=200;
      tile_series.tile_size=nelements-400;
      tile_series.tile_skip=nelements;
      
      dim3 grid(nblocks,1);
      sort_plow_convex_convex_simple_configuration(
	  stream1,
	  list_on_device_uptr.get(),
	  nelements,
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

    }

    {
      const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block; 
      MacroTileSeries tile_series;
      tile_series.first_tile_start=0;
      tile_series.tile_size=200;
      tile_series.tile_skip=800;
      
      dim3 grid(nblocks,2);
      sort_plow_blocked_blocked_simple_configuration(
	  stream1,
	  list_on_device_uptr.get(),
	  nelements,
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

    }

    
    nsort_macro_tile(list_copy.data(),
		     list_copy.size(),
		     base_gap,
		     base_gap);
    
    cudaStreamSynchronize(stream1);
    sync_copy_from_device(list_on_device_uptr,list);

    for(int ielement=0; ielement<list.size() ; ielement++){
      CAPTURE(ielement);
      CHECK(list[ielement]==list_copy[ielement]);
    }
  }

  SECTION("(1;32)"){
    auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);

    cudaStream_t stream1;
    cudaStreamCreate(&stream1);

    const int chain_offset = 0;
    const int nchains_per_block = 1 ;
    const int nthreads_per_chain = 32;
    {
      const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block; 
      MacroTileSeries tile_series;
      tile_series.first_tile_start=200;
      tile_series.tile_size=nelements-400;
      tile_series.tile_skip=nelements;
      
      dim3 grid(nblocks,1);
      sort_plow_convex_convex_simple_configuration(
	  stream1,
	  list_on_device_uptr.get(),
	  nelements,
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

    }

    {
      const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block; 
      MacroTileSeries tile_series;
      tile_series.first_tile_start=0;
      tile_series.tile_size=200;
      tile_series.tile_skip=800;
      
      dim3 grid(nblocks,2);
      sort_plow_blocked_blocked_simple_configuration(
	  stream1,
	  list_on_device_uptr.get(),
	  nelements,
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

    }

    
    nsort_macro_tile(list_copy.data(),
		     list_copy.size(),
		     base_gap,
		     base_gap);
    
    cudaStreamSynchronize(stream1);
    sync_copy_from_device(list_on_device_uptr,list);

    for(int ielement=0; ielement<list.size() ; ielement++){
      CAPTURE(ielement);
      CHECK(list[ielement]==list_copy[ielement]);
    }
  }
}


