
#include <iostream>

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


TEST_CASE("stream aware sorting extracted Chain","[stream_aware][e1000][extracted_chain]"){
  using namespace prattsort::optsort::stream_aware;
  using namespace prattsort_utility;
  constexpr int nelements = 1'000;
  std::vector<float> list(nelements);
  const int seed = GENERATE(4243414);
  CAPTURE(seed);
  random_fill(list, seed, 1000);
  std::vector<float> list_copy(list);

  auto list_on_device_uptr  = sync_copy_to_device(list);

  constexpr int base_gap = 32;
  const std::vector<int> relative_gaps{
      1,
	2,
	2*2,
	2*2*2,
	2*2*2*2,
	3,
	3*2,
	3*2*2,
	3*2*2*2,
	3*3,
	3*3*2,
	3*3*3
    };

  SECTION("automatic gap generation"){
    auto generator = prattsort::RowwisePassGenerator((nelements+base_gap-1)/base_gap);
    std::vector<int> relative_gaps2{};
    while(not generator.is_exhausted()){
      relative_gaps2.insert(relative_gaps2.begin(),generator.next());
    }
    REQUIRE(relative_gaps.size() == relative_gaps2.size());

    for(int igap=0; igap < relative_gaps.size() ; ++igap){
      CHECK(relative_gaps[igap] == relative_gaps2[igap]);
    }

  }
  
  SECTION ("simple configuration"){

    auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);
  
    cudaStream_t stream1;
    cudaStreamCreate(&stream1);
    const int nthreads_per_block = 32 ;
    const int nblocks = 1; 
    sort_extracted_chain_simple_config(stream1,
				       list_on_device_uptr.get(),
				       list.size(),
				       base_gap,
				       relative_gaps_on_device_uptr.get(),
				       relative_gaps.data(),
				       relative_gaps.size(),
				       nthreads_per_block,
				       nblocks
				       );
    
    cudaStreamSynchronize(stream1);
    sync_copy_from_device(list_on_device_uptr,list);

    nsort_macro_tile(list_copy.data(), list_copy.size(),32,32);
    for(int ielement=0; ielement<list.size() ; ielement++){
      CAPTURE(ielement);
      CHECK(list[ielement]==list_copy[ielement]);
    }  
  }

  SECTION ("galloping kernel"){

    auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);
  
    cudaStream_t stream1;
    cudaStreamCreate(&stream1);
    const int nthreads_per_block = 32 ;
    const int nblocks = 1; 
    sort_extracted_chain_galloping_kernel(stream1,
				       list_on_device_uptr.get(),
				       list.size(),
				       base_gap,
				       relative_gaps_on_device_uptr.get(),
				       relative_gaps.data(),
				       relative_gaps.size(),
				       nthreads_per_block,
				       nblocks
				       );
    
    cudaStreamSynchronize(stream1);
    sync_copy_from_device(list_on_device_uptr,list);

    nsort_macro_tile(list_copy.data(), list_copy.size(),32,32);
    for(int ielement=0; ielement<list.size() ; ielement++){
      CAPTURE(ielement);
      CHECK(list[ielement]==list_copy[ielement]);
    }  
  }

  SECTION ("config (32,1;gl)"){

    auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);
  
    cudaStream_t stream1;
    cudaStreamCreate(&stream1);
    const int nthreads_per_chain =1 ;
    const int nchains_per_block = 32;
    const int nblocks = 1; 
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
    
    cudaStreamSynchronize(stream1);
    sync_copy_from_device(list_on_device_uptr,list);

    nsort_macro_tile(list_copy.data(), list_copy.size(),32,32);
    for(int ielement=0; ielement<list.size() ; ielement++){
      CAPTURE(ielement);
      CHECK(list[ielement]==list_copy[ielement]);
    }  
  }

  SECTION ("config (16,2;gl)"){

    auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);
  
    cudaStream_t stream1;
    cudaStreamCreate(&stream1);
    const int nthreads_per_chain = 2 ;
    const int nchains_per_block = 16;
    const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block; 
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
    
    cudaStreamSynchronize(stream1);
    sync_copy_from_device(list_on_device_uptr,list);

    nsort_macro_tile(list_copy.data(), list_copy.size(),32,32);
    for(int ielement=0; ielement<list.size() ; ielement++){
      CAPTURE(ielement);
      CHECK(list[ielement]==list_copy[ielement]);
    }  
  }

  SECTION ("config (8,4;gl)"){

    auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);
  
    cudaStream_t stream1;
    cudaStreamCreate(&stream1);
    const int nthreads_per_chain = 4 ;
    const int nchains_per_block = 8;
    const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block; 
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
    
    cudaStreamSynchronize(stream1);
    sync_copy_from_device(list_on_device_uptr,list);

    nsort_macro_tile(list_copy.data(), list_copy.size(),32,32);
    for(int ielement=0; ielement<list.size() ; ielement++){
      CAPTURE(ielement);
      CHECK(list[ielement]==list_copy[ielement]);
    }  
  }

  SECTION ("config (4,8;gl)"){

    auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);
  
    cudaStream_t stream1;
    cudaStreamCreate(&stream1);
    const int nthreads_per_chain = 8 ;
    const int nchains_per_block = 4;
    const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block; 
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
    
    cudaStreamSynchronize(stream1);
    sync_copy_from_device(list_on_device_uptr,list);

    nsort_macro_tile(list_copy.data(), list_copy.size(),32,32);
    for(int ielement=0; ielement<list.size() ; ielement++){
      CAPTURE(ielement);
      CHECK(list[ielement]==list_copy[ielement]);
    }  
  }

  SECTION ("config (2,16;gl)"){

    auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);
  
    cudaStream_t stream1;
    cudaStreamCreate(&stream1);
    const int nthreads_per_chain = 16 ;
    const int nchains_per_block = 2;
    const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block; 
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
    
    cudaStreamSynchronize(stream1);
    sync_copy_from_device(list_on_device_uptr,list);

    nsort_macro_tile(list_copy.data(), list_copy.size(),32,32);
    for(int ielement=0; ielement<list.size() ; ielement++){
      CAPTURE(ielement);
      CHECK(list[ielement]==list_copy[ielement]);
    }  
  }

  SECTION ("config (1,32;gl)"){

    auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);
  
    cudaStream_t stream1;
    cudaStreamCreate(&stream1);
    const int nthreads_per_chain = 32 ;
    const int nchains_per_block = 1;
    const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block; 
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
    
    cudaStreamSynchronize(stream1);
    sync_copy_from_device(list_on_device_uptr,list);

    nsort_macro_tile(list_copy.data(), list_copy.size(),32,32);
    for(int ielement=0; ielement<list.size() ; ielement++){
      CAPTURE(ielement);
      CHECK(list[ielement]==list_copy[ielement]);
    }  
  }

  SECTION ("config (32,1)"){

    auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);
  
    cudaStream_t stream1;
    cudaStreamCreate(&stream1);
    const int nchains_per_block = 32;
    const int nthreads_per_chain =1 ;
    const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block; 
    sort_extracted_chain_tiled_block(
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
    
    cudaStreamSynchronize(stream1);
    sync_copy_from_device(list_on_device_uptr,list);

    nsort_macro_tile(list_copy.data(), list_copy.size(),32,32);
    for(int ielement=0; ielement<list.size() ; ielement++){
      CAPTURE(ielement);
      CHECK(list[ielement]==list_copy[ielement]);
    }  
  }
  
  SECTION ("config (16,2)"){

    auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);
  
    cudaStream_t stream1;
    cudaStreamCreate(&stream1);
    const int nchains_per_block = 16;
    const int nthreads_per_chain = 2;
    const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block; 
    sort_extracted_chain_tiled_block(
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
    
    cudaStreamSynchronize(stream1);
    sync_copy_from_device(list_on_device_uptr,list);

    nsort_macro_tile(list_copy.data(), list_copy.size(),32,32);
    for(int ielement=0; ielement<list.size() ; ielement++){
      CAPTURE(ielement);
      CHECK(list[ielement]==list_copy[ielement]);
    }  
  }

  SECTION ("config (8,4)"){

    auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);
  
    cudaStream_t stream1;
    cudaStreamCreate(&stream1);
    const int nchains_per_block = 8;
    const int nthreads_per_chain =4 ;
    const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block; 
    sort_extracted_chain_tiled_block(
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
    
    cudaStreamSynchronize(stream1);
    sync_copy_from_device(list_on_device_uptr,list);

    nsort_macro_tile(list_copy.data(), list_copy.size(),32,32);
    for(int ielement=0; ielement<list.size() ; ielement++){
      CAPTURE(ielement);
      CHECK(list[ielement]==list_copy[ielement]);
    }  
  }
    
  SECTION ("config (4,8)"){

    auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);
  
    cudaStream_t stream1;
    cudaStreamCreate(&stream1);
    const int nchains_per_block = 4;
    const int nthreads_per_chain = 8 ;
    const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block; 
    sort_extracted_chain_tiled_block(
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
    
    cudaStreamSynchronize(stream1);
    sync_copy_from_device(list_on_device_uptr,list);

    nsort_macro_tile(list_copy.data(), list_copy.size(),32,32);
    for(int ielement=0; ielement<list.size() ; ielement++){
      CAPTURE(ielement);
      CHECK(list[ielement]==list_copy[ielement]);
    }  
  }

  SECTION ("config (2,16)"){

    auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);
  
    cudaStream_t stream1;
    cudaStreamCreate(&stream1);
    const int nchains_per_block = 2;
    const int nthreads_per_chain = 16 ;
    const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block; 
    sort_extracted_chain_tiled_block(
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
    
    cudaStreamSynchronize(stream1);
    sync_copy_from_device(list_on_device_uptr,list);

    nsort_macro_tile(list_copy.data(), list_copy.size(),32,32);
    for(int ielement=0; ielement<list.size() ; ielement++){
      CAPTURE(ielement);
      CHECK(list[ielement]==list_copy[ielement]);
    }  
  }

  SECTION ("config (1,32)"){

    auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);
  
    cudaStream_t stream1;
    cudaStreamCreate(&stream1);
    const int nchains_per_block = 1;
    const int nthreads_per_chain = 32 ;
    const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block; 
    sort_extracted_chain_tiled_block(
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
    
    cudaStreamSynchronize(stream1);
    sync_copy_from_device(list_on_device_uptr,list);

    nsort_macro_tile(list_copy.data(), list_copy.size(),32,32);
    for(int ielement=0; ielement<list.size() ; ielement++){
      CAPTURE(ielement);
      CHECK(list[ielement]==list_copy[ielement]);
    }  
  }

}


TEST_CASE("stream aware sorting extracted Chain","[stream_aware][e20_000_000][extracted_chain]"){
  using namespace prattsort::optsort::stream_aware;
  using namespace prattsort_utility;
  constexpr int nelements = 20'000'000;
  std::vector<float> list(nelements);
  const int seed = GENERATE(4243414);
  CAPTURE(seed);
  random_fill(list, seed, 20'000'000);
  std::vector<float> list_copy(list);

  auto list_on_device_uptr  = sync_copy_to_device(list);

  /*
  constexpr int base_gap = static_cast<int>(std::pow(2.0,24));
  std::cout << " base_gap:" <<  base_gap << std::endl;
  const std::vector<int> relative_gaps{
    1
  };
  */
  
  constexpr int base_gap = static_cast<int>(std::pow(2.0,16));
  const std::vector<int> relative_gaps{
      1,
      2,
      2*2,
      2*2*2,
      2*2*2*2,
      2*2*2*2*2,
      2*2*2*2*2*2,
      2*2*2*2*2*2*2,
      2*2*2*2*2*2*2*2,
      3,
      3*2,
      3*2*2,
      3*2*2*2,
      3*2*2*2*2,
      3*2*2*2*2*2,
      3*2*2*2*2*2*2,
      3*3,
      3*3*2,
      3*3*2*2,
      3*3*2*2*2,
      3*3*2*2*2*2,
      3*3*2*2*2*2*2,
      3*3*3,
      3*3*3*2,
      3*3*3*2*2,
      3*3*3*2*2*2,
      3*3*3*3,
      3*3*3*3*2,
      3*3*3*3*3
      };

  
  SECTION ("simple configuration"){

    auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);
  
    cudaStream_t stream1;
    cudaStreamCreate(&stream1);
    const int nthreads_per_block = 32 ;
    const int nblocks = (base_gap +nthreads_per_block -1)/nthreads_per_block; 
    sort_extracted_chain_simple_config(stream1,
				       list_on_device_uptr.get(),
				       list.size(),
				       base_gap,
				       relative_gaps_on_device_uptr.get(),
				       relative_gaps.data(),
				       relative_gaps.size(),
				       nthreads_per_block,
				       nblocks
				       );
    
    cudaStreamSynchronize(stream1);
    sync_copy_from_device(list_on_device_uptr,list);

    nsort_macro_tile(list_copy.data(), list_copy.size(),base_gap,base_gap);
    for(int ielement=0; ielement<list.size() ; ielement++){
      CAPTURE(ielement);
      CHECK(list[ielement]==list_copy[ielement]);
    }  
  }

  SECTION ("galloping kernel"){

    auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);
  
    cudaStream_t stream1;
    cudaStreamCreate(&stream1);
    const int nthreads_per_block = 32 ;
    const int nblocks = (base_gap +nthreads_per_block -1)/nthreads_per_block; 
    sort_extracted_chain_galloping_kernel(stream1,
				       list_on_device_uptr.get(),
				       list.size(),
				       base_gap,
				       relative_gaps_on_device_uptr.get(),
				       relative_gaps.data(),
				       relative_gaps.size(),
				       nthreads_per_block,
				       nblocks
				       );
    
    cudaStreamSynchronize(stream1);
    sync_copy_from_device(list_on_device_uptr,list);

    nsort_macro_tile(list_copy.data(), list_copy.size(),base_gap,base_gap);
    for(int ielement=0; ielement<list.size() ; ielement++){
      CAPTURE(ielement);
      CHECK(list[ielement]==list_copy[ielement]);
    }  
  }

  SECTION ("config (32,1;gl)"){

    auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);
  
    cudaStream_t stream1;
    cudaStreamCreate(&stream1);
    const int nthreads_per_chain =1 ;
    const int nchains_per_block = 32;
    const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block; 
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
    
    cudaStreamSynchronize(stream1);
    sync_copy_from_device(list_on_device_uptr,list);

    nsort_macro_tile(list_copy.data(), list_copy.size(),base_gap,base_gap);
    for(int ielement=0; ielement<list.size() ; ielement++){
      CAPTURE(ielement);
      CHECK(list[ielement]==list_copy[ielement]);
    }  
  }

  SECTION ("config (16,2;gl)"){

    auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);
  
    cudaStream_t stream1;
    cudaStreamCreate(&stream1);
    const int nthreads_per_chain = 2 ;
    const int nchains_per_block = 16;
    const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block; 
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
    
    cudaStreamSynchronize(stream1);
    sync_copy_from_device(list_on_device_uptr,list);

    nsort_macro_tile(list_copy.data(), list_copy.size(),base_gap,base_gap);
    for(int ielement=0; ielement<list.size() ; ielement++){
      CAPTURE(ielement);
      CHECK(list[ielement]==list_copy[ielement]);
    }  
  }

  SECTION ("config (8,4;gl)"){

    auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);
  
    cudaStream_t stream1;
    cudaStreamCreate(&stream1);
    const int nthreads_per_chain = 4 ;
    const int nchains_per_block = 8;
    const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block; 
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
    
    cudaStreamSynchronize(stream1);
    sync_copy_from_device(list_on_device_uptr,list);

    nsort_macro_tile(list_copy.data(), list_copy.size(),base_gap,base_gap);
    for(int ielement=0; ielement<list.size() ; ielement++){
      CAPTURE(ielement);
      CHECK(list[ielement]==list_copy[ielement]);
    }  
  }

  SECTION ("config (4,8;gl)"){

    auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);
  
    cudaStream_t stream1;
    cudaStreamCreate(&stream1);
    const int nthreads_per_chain = 8 ;
    const int nchains_per_block = 4;
    const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block; 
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
    
    cudaStreamSynchronize(stream1);
    sync_copy_from_device(list_on_device_uptr,list);

    nsort_macro_tile(list_copy.data(), list_copy.size(),base_gap,base_gap);
    for(int ielement=0; ielement<list.size() ; ielement++){
      CAPTURE(ielement);
      CHECK(list[ielement]==list_copy[ielement]);
    }  
  }

  SECTION ("config (2,16;gl)"){

    auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);
  
    cudaStream_t stream1;
    cudaStreamCreate(&stream1);
    const int nthreads_per_chain = 16 ;
    const int nchains_per_block = 2;
    const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block; 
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
    
    cudaStreamSynchronize(stream1);
    sync_copy_from_device(list_on_device_uptr,list);

    nsort_macro_tile(list_copy.data(), list_copy.size(),base_gap,base_gap);
    for(int ielement=0; ielement<list.size() ; ielement++){
      CAPTURE(ielement);
      CHECK(list[ielement]==list_copy[ielement]);
    }  
  }

  SECTION ("config (1,32;gl)"){

    auto relative_gaps_on_device_uptr  = sync_copy_to_device(relative_gaps);
  
    cudaStream_t stream1;
    cudaStreamCreate(&stream1);
    const int nthreads_per_chain = 32 ;
    const int nchains_per_block = 1;
    const int nblocks = (base_gap +nchains_per_block -1)/nchains_per_block; 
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
    
    cudaStreamSynchronize(stream1);
    sync_copy_from_device(list_on_device_uptr,list);
    nsort_macro_tile(list_copy.data(), list_copy.size(),base_gap,base_gap);

    for(int ielement=0; ielement<list.size() ; ielement++){
      CAPTURE(ielement);
      CHECK(list[ielement]==list_copy[ielement]);
    }  
  }
  
}
