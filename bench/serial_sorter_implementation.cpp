#include <benchmark/benchmark.h>


#include "private/serial_sorter_implementation.hpp"
#include "utility/fill_sort.hpp"


static void BM_SerialSorterImplementation1000000(benchmark::State& state)
{
  using namespace prattsort::optsort;
  using namespace prattsort_utility;
  constexpr int nelements = 1000000; 
  std::vector<float> list(nelements);
  const int seed = 4243414;
  random_fill(list, seed);
  //  std::vector<float> list_copy(list);
  //  nsort_macro_tile(list_copy.data(), list_copy.size(), 1,1);

  for (auto _: state){
    auto sorter = SerialSorterImplementation::create(list);

  
    // extracted_subsequence 3*3*3*3*3 *3*3*3;
    {
      int base_gap=3*3*3*3*3 *3*3*3;
      std::vector<int> gaps{1*3*3*3*3,
			    1*3*3*3*2*2,
			    1*3*3*3*2,
			    1*3*3*3,
			    1*3*3*2*2*2*2,
			    1*3*3*2*2*2,
			    1*3*3*2*2,
			    1*3*3*2,
			    1*3*3,
			    1*3*2*2*2*2*2,
			    1*3*2*2*2*2,
			    1*3*2*2*2,
			    1*3*2*2,
			    1*3*2,
			    1*3,
			    1*2*2*2*2*2*2*2,
			    1*2*2*2*2*2*2,
			    1*2*2*2*2*2,
			    1*2*2*2*2,
			    1*2*2*2,
			    1*2*2,
			    1*2,
			    1,
			  
      };
      sorter.sort_extracted_subsequence(base_gap,
					gaps,
					32,
					48*1024);
    }

    // extracted_subsequence 3*3*3*3 *2*2*2*2*2*2;
    {
      int base_gap= 3*3*3*3 *2*2*2*2*2*2;
      std::vector<int> gaps{1*3*3*3*2*2,
			    1*3*3*3*2,
			    1*3*3*3,
			    1*3*3*2*2*2*2,
			    1*3*3*2*2*2,
			    1*3*3*2*2,
			    1*3*3*2,
			    1*3*3,
			    1*3*2*2*2*2*2*2,
			    1*3*2*2*2*2*2,
			    1*3*2*2*2*2,
			    1*3*2*2*2,
			    1*3*2*2,
			    1*3*2,
			    1*3,
			    1*2*2*2*2*2*2*2,
			    1*2*2*2*2*2*2,
			    1*2*2*2*2*2,
			    1*2*2*2*2,
			    1*2*2*2,
			    1*2*2,
			    1*2,
			    1,
			  
      };
      sorter.sort_extracted_subsequence(base_gap,
					gaps,
					32,
					48*1024);
    }

    // extracted_subsequence 2*2*2*2*2 *2*2*2*2*2 *2*2;
    {
      int base_gap= 2*2*2*2*2 *2*2*2*2*2 *2*2;
      std::vector<int> gaps{1*3*3*3*2*2*2,
			    1*3*3*3*2*2,
			    1*3*3*3*2,
			    1*3*3*3,
			    1*3*3*2*2*2*2,
			    1*3*3*2*2*2,
			    1*3*3*2*2,
			    1*3*3*2,
			    1*3*3,
			    1*3*2*2*2*2*2*2,
			    1*3*2*2*2*2*2,
			    1*3*2*2*2*2,
			    1*3*2*2*2,
			    1*3*2*2,
			    1*3*2,
			    1*3,
			    1*2*2*2*2*2*2*2,
			    1*2*2*2*2*2*2,
			    1*2*2*2*2*2,
			    1*2*2*2*2,
			    1*2*2*2,
			    1*2*2,
			    1*2,
			    1,
			  
      };
      sorter.sort_extracted_subsequence(base_gap,
					gaps,
					32,
					48*1024);
    }


    //combined 3*3*3*3 *2*2*2 
    {
      int base_gap = 3*3*3*3 *2*2*2 ; 
      std::vector<int> gaps{1*3*3*3*2*2,
			    1*3*3*3*2,
			    1*3*3*3,
			    1*3*3*2*2,
			    1*3*3*2,
			    1*3*3,
			    1*3*2*2,
			    1*3*2,
			    1*3,
			    1*2*2,
			    1*2,
			    1
      };
      std::vector<int> macro_tile_starts{0};
      std::vector<int> macro_tile_ends{static_cast<int>(sorter.list_size())};
      sorter.sort_large_plow_blocked_blocked(base_gap,
					     gaps,
					     macro_tile_starts,
					     macro_tile_ends,
					     32,
					     48*1024);
    }

  
    // combined 3*3*3*3 
    {
      int base_gap = 3*3*3*3 ;
      std::vector<int> gaps{1*3*3*3*2*2,
			    1*3*3*3*2,
			    1*3*3*3,
			    1*3*3*2*2,
			    1*3*3*2,
			    1*3*3,
			    1*3*2*2,
			    1*3*2,
			    1*3,
			    1*2*2,
			    1*2,
			    1
      };

      int nconvex_tiles = 12;
      int nblocked_tiles = 13;

      std::vector<int> convex_starts{};
      convex_starts.reserve(nblocked_tiles);

      std::vector<int> blocked_starts{};
      blocked_starts.reserve(nblocked_tiles);

      // length of a pair (blocked, convex) 
      int tile_pair_size = (((sorter.list_size()/(nconvex_tiles+nblocked_tiles)*2) +32 -1)/32) *32;

      // a convex tile has to be a multiple of base_gap.
      int convex_tile_size = ((tile_pair_size/2)/base_gap)*base_gap; 
    
    

      for (int iconvex_tile = 0; iconvex_tile < nconvex_tiles; ++iconvex_tile){
	int pair_end = (iconvex_tile +1)*tile_pair_size;
	convex_starts.push_back(pair_end-convex_tile_size);
      }
      {
	sorter.sort_large_plow_convex_convex(base_gap,
					     gaps,
					     convex_starts,
					     convex_tile_size,
					     32,
					     48*1024);
      }
      for (int iblocked_tile = 0; iblocked_tile < nblocked_tiles; ++iblocked_tile){
	int pair_end = (iblocked_tile)*tile_pair_size;
	blocked_starts.push_back(pair_end);
      }
      auto & blocked_ends = convex_starts;
      blocked_ends.push_back(sorter.list_size());
      {
	sorter.sort_large_plow_blocked_blocked(base_gap,
					       gaps,
					       blocked_starts,
					       blocked_ends,
					       32,
					       48*1024);
      }
    
    }
  

    // combined 2*2*2*2*2 *2*2*2*2
    {
      int base_gap= 2*2*2*2*2 *2*2*2*2;
      std::vector<int> gaps{1*3*3*3*2*2,
			    1*3*3*3*2,
			    1*3*3*3,
			    1*3*3*2*2,
			    1*3*3*2,
			    1*3*3,
			    1*3*2*2,
			    1*3*2,
			    1*3,
			    1*2*2,
			    1*2,
			    1
      };
      std::vector<int> macro_tile_starts{0};
      std::vector<int> macro_tile_ends{static_cast<int>(sorter.list_size())};
      sorter.sort_large_plow_blocked_blocked(base_gap,
					     gaps,
					     macro_tile_starts,
					     macro_tile_ends,
					     32,
					     48*1024);
    }
   
    // combined 2*2*2*2*2 *2
    {
      int base_gap= 2*2*2*2*2 *2;
      std::vector<int> gaps{1*3*3*3*2*2,
			    1*3*3*3*2,
			    1*3*3*3,
			    1*3*3*2*2,
			    1*3*3*2,
			    1*3*3,
			    1*3*2*2,
			    1*3*2,
			    1*3,
			    1*2*2,
			    1*2,
			    1
      };

      int nblocked_tiles = 13;
      int nconvex_tiles = 12;

      std::vector<int> convex_starts{};
      convex_starts.reserve(nblocked_tiles);

      std::vector<int> blocked_starts{};
      blocked_starts.reserve(nblocked_tiles);

      // length of a pair (blocked, convex)
      // rounded up to the next multiple of the bus width/warp size
      int tile_pair_size = (((sorter.list_size()/(nconvex_tiles+nblocked_tiles)*2) +32 -1)/32) *32;

      // a convex tile has to be a multiple of base_gap.
      // convex tile size must be a multiple of the base_gap
      int convex_tile_size = ((tile_pair_size/2)/base_gap)*base_gap; 
    
    

      for (int iconvex_tile = 0; iconvex_tile < nconvex_tiles; ++iconvex_tile){
	int pair_end = (iconvex_tile +1)*tile_pair_size;
	convex_starts.push_back(pair_end-convex_tile_size);
      }
      {
	sorter.sort_large_plow_convex_convex(base_gap,
					     gaps,
					     convex_starts,
					     convex_tile_size,
					     32,
					     48*1024);
      }
      for (int iblocked_tile = 0; iblocked_tile < nblocked_tiles; ++iblocked_tile){
	int pair_end = (iblocked_tile)*tile_pair_size;
	blocked_starts.push_back(pair_end);
      }
      auto & blocked_ends = convex_starts;
      blocked_ends.push_back(sorter.list_size());
      {
	sorter.sort_large_plow_blocked_blocked(base_gap,
					       gaps,
					       blocked_starts,
					       blocked_ends,
					       32,
					       48*1024);
      }
    
    
        
    }

    // combined 2*2*2
    {
      int base_gap= 2*2*2;
      std::vector<int> gaps{1*3*3*3*2*2,
			    1*3*3*3*2,
			    1*3*3*3,
			    1*3*3*2*2,
			    1*3*3*2,
			    1*3*3,
			    1*3*2*2,
			    1*3*2,
			    1*3,
			    1*2*2,
			    1*2,
			    1
      };
      int nblocked_macro_tiles = 13;
      int nconvex_macro_tiles = 12;

      int ntile_pairs = nconvex_macro_tiles;

      // gcd = 8
      //scm = 32
      int tile_pair_size = 80000; 
      int convex_tile_size = 40000; // because 40000 is divisible by 8 and 32.

      std::vector<int> blocked_tile_starts{};
      blocked_tile_starts.reserve(ntile_pairs+1);
    
      std::vector<int> convex_tile_starts{};
      convex_tile_starts.reserve(ntile_pairs+1);
    
      for (int iconvex_tile = 0; iconvex_tile <ntile_pairs; iconvex_tile++){
	convex_tile_starts.push_back(tile_pair_size*(iconvex_tile+1)-convex_tile_size );
      }
      {
	sorter.sort_large_plow_convex_convex(base_gap,
					     gaps,
					     convex_tile_starts,
					     convex_tile_size,
					     32,
					     48*1024);
      };

      {
	for (int iblocked_tile = 0; iblocked_tile <nblocked_macro_tiles; iblocked_tile++){
	  blocked_tile_starts.push_back(tile_pair_size*iblocked_tile);
	}
	auto & blocked_tile_ends = convex_tile_starts;
	blocked_tile_ends.push_back(sorter.list_size());
	sorter.sort_large_plow_blocked_blocked(base_gap,
					       gaps,
					       blocked_tile_starts,
					       blocked_tile_ends,
					       32,
					       48*1024);
      }

    }

    // combined 1
    {
      int base_gap= 1;
      std::vector<int> gaps{1*3*3*3*2*2,
			    1*3*3*3*2,
			    1*3*3*3,
			    1*3*3*2*2,
			    1*3*3*2,
			    1*3*3,
			    1*3*2*2,
			    1*3*2,
			    1*3,
			    1*2*2,
			    1*2,
			    1
      };
      int nblocked_macro_tiles = 13;
      int nconvex_macro_tiles = 12;

      int ntile_pairs = nconvex_macro_tiles;

      // gcd = 8
      //scm = 32
      int tile_pair_size = 80000; 
      int convex_tile_size = 40000; // because 40000 is divisible by 8 and 32.

      std::vector<int> blocked_tile_starts{};
      blocked_tile_starts.reserve(ntile_pairs+1);
    
      std::vector<int> convex_tile_starts{};
      convex_tile_starts.reserve(ntile_pairs+1);
    
      for (int iconvex_tile = 0; iconvex_tile <ntile_pairs; iconvex_tile++){
	convex_tile_starts.push_back(tile_pair_size*(iconvex_tile+1)-convex_tile_size );
      }
      {
	sorter.sort_large_plow_convex_convex(base_gap,
					     gaps,
					     convex_tile_starts,
					     convex_tile_size,
					     32,
					     48*1024);
      };

      {
	for (int iblocked_tile = 0; iblocked_tile <nblocked_macro_tiles; iblocked_tile++){
	  blocked_tile_starts.push_back(tile_pair_size*iblocked_tile);
	}
	auto & blocked_tile_ends = convex_tile_starts;
	blocked_tile_ends.push_back(sorter.list_size());
	sorter.sort_large_plow_blocked_blocked(base_gap,
					       gaps,
					       blocked_tile_starts,
					       blocked_tile_ends,
					       32,
					       48*1024);
      }
    }
    sorter.extract_result(list);
  }
}
    
BENCHMARK(BM_SerialSorterImplementation1000000);
