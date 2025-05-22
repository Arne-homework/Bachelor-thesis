#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <cassert>

#include <iostream>
#include <string>

#include "private/serial_sorter_implementation.hpp"
#include "utility/fill_sort.hpp"




TEST_CASE("test SerialSorterImplementation with 100 elements", "[SerialSorterImplementation,extracted_subsequence,large_plow_blocked_blocked]"){
  using namespace prattsort::optsort;
  using namespace prattsort_utility;
  constexpr int nelements = 100; 
  std::vector<float> list(nelements);
  const int seed = 4243414;
  CAPTURE(seed);
  random_fill(list, seed, nelements);
  std::vector<float> list_copy(list);
  //  nsort_macro_tile(list_copy.data(), list_copy.size(), 9,9);
  //  nsort_macro_tile(list_copy.data(), list_copy.size(), 8,8); // not needed, but for clarity...
  nsort_macro_tile(list_copy.data(), list_copy.size(), 1,1);

  auto sorter = SerialSorterImplementation::create(list);

  {
    std::vector<int> gaps{1*3*3,
			  1*3*2,
			  1*3,
			  1*2*2*2,
			  1*2*2,
			  1*2,
			  1,
			  
    };
    int base_gap=3*3;
    sorter.sort_extracted_subsequence(base_gap,
				      gaps,
				      32,
				      48*1024);
  }

  {
    std::vector<int> gaps{1*3*2*2,
			  1*3*2,
			  1*3,
			  1*2*2*2,
			  1*2*2,
			  1*2,
			  1,
			  
    };
    int base_gap=2*2*2;
    sorter.sort_extracted_subsequence(base_gap,
				      gaps,
				      32,
				      48*1024);
  }

  {
      std::vector<int> gaps{1*3*2,
			    1*3,
			    1*2,
			    1
      };
      std::vector<int> macro_tile_starts{0};
      std::vector<int> macro_tile_ends{static_cast<int>(sorter.list_size())};
      int base_gap = 2;
      sorter.sort_large_plow_blocked_blocked(base_gap,
					   gaps,
					   macro_tile_starts,
					   macro_tile_ends,
					   32,
					   48*1024);
  }

  {
      std::vector<int> gaps{1*3,
			    1
      };
      std::vector<int> macro_tile_starts{0};
      std::vector<int> macro_tile_ends{static_cast<int>(sorter.list_size())};
      int base_gap = 1;
      sorter.sort_large_plow_blocked_blocked(base_gap,
					     gaps,
					     macro_tile_starts,
					     macro_tile_ends,
					     32,
					     48*1024);
  }

  
  sorter.extract_result(list);
  for(int ielement=0; ielement<list.size() ; ielement++){
    CAPTURE(ielement);
    CHECK(list[ielement]==list_copy[ielement]);
  }  

}




TEST_CASE("test SerialSorterImplementation with 1_000_000 elements", "[SerialSorterImplementation,extracted_subsequence,large_plow_blocked_blocked]"){
  using namespace prattsort::optsort;
  using namespace prattsort_utility;
  constexpr int nelements = 1000000; 
  std::vector<float> list(nelements);
  const int seed = GENERATE(4243414);
  CAPTURE(seed);
  random_fill(list, seed);
  std::vector<float> list_copy(list);
  /*  nsort_macro_tile(list_copy.data(), list_copy.size(), 6561,6561);
  nsort_macro_tile(list_copy.data(), list_copy.size(), 5184,5184);
  nsort_macro_tile(list_copy.data(), list_copy.size(), 4096,4096);
  nsort_macro_tile(list_copy.data(), list_copy.size(), 648,648);
  nsort_macro_tile(list_copy.data(), list_copy.size(), 81,81);
  nsort_macro_tile(list_copy.data(), list_copy.size(), 512,512);
  nsort_macro_tile(list_copy.data(), list_copy.size(), 64,64);
  nsort_macro_tile(list_copy.data(), list_copy.size(), 8,8);*/
  nsort_macro_tile(list_copy.data(), list_copy.size(), 1,1);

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


  // blocked_blocked 3*3*3*3 *2*2*2 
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

  
  // blocked_blocked 3*3*3*3 
  {
    int base_gap = 3*3*3*3 ; //2*2*2*2*2 *2*2*2*2;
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

  // blocked_blocked 2*2*2*2*2 *2*2*2*2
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
    int macro_tile_length = static_cast<int>(sorter.list_size());
    sorter.sort_large_plow_blocked_blocked(base_gap,
					   gaps,
					   macro_tile_starts,
					   macro_tile_ends,
					   32,
					   48*1024);
  }

  // blocked_blocked 2*2*2*2*2 *2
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
    std::vector<int> macro_tile_starts{0};
    std::vector<int> macro_tile_ends{static_cast<int>(sorter.list_size())};
    sorter.sort_large_plow_blocked_blocked(base_gap,
					   gaps,
					   macro_tile_starts,
					   macro_tile_ends,
					   32,
					   48*1024);
  }

  // blocked_blocked 2*2*2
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
    std::vector<int> macro_tile_starts{0};
    std::vector<int> macro_tile_ends{static_cast<int>(sorter.list_size())};
    sorter.sort_large_plow_blocked_blocked(base_gap,
					   gaps,
					   macro_tile_starts,
					   macro_tile_ends,
					   32,
					   48*1024);
  }

  // blocked_blocked 1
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
    std::vector<int> macro_tile_starts{0};
    std::vector<int> macro_tile_ends{static_cast<int>(sorter.list_size())};
    sorter.sort_large_plow_blocked_blocked(base_gap,
					   gaps,
					   macro_tile_starts,
					   macro_tile_ends,
					   32,
					   48*1024);
  }
  sorter.extract_result(list);
  for(int ielement=0; ielement<list.size() ; ielement++){
    CAPTURE(ielement);
    CHECK(list[ielement]==list_copy[ielement]);
  }  
}

TEST_CASE("test SerialSorterImplementation.large_plow_convex_convex with 30 elements", "[SerialSorterImplementation,extracted_subsequence,large_plow_convex_convex]"){
  using namespace prattsort::optsort;
  using namespace prattsort_utility;

  constexpr int nelements = 30; 
  std::vector<float> list(nelements);
  const int seed = GENERATE(4243414, 784323,998234);
  CAPTURE(seed);
  random_fill(list, seed);
  std::vector<float> list_copy(list);
  nsort_macro_tile(list_copy.data(), list_copy.size(), 9,9);
  nsort_macro_tile(list_copy.data(), list_copy.size(), 6,6);
  nsort_macro_tile(list_copy.data(), list_copy.size(), 4,4);

  auto sorter = SerialSorterImplementation::create(list);


  {
    std::vector<int> gaps{27,18,9,24,12,6,16,8,4};
    int base_gap=1;
    sorter.sort_extracted_subsequence(base_gap,
				      gaps,
				      32,
				      48*1024);
  }
  SECTION("test extracted_subsequence"){
    sorter.extract_result(list);
    for(int ielement=0; ielement<list.size() ; ielement++){
      CAPTURE(ielement);
      CHECK(list[ielement]==list_copy[ielement]);
    }
  }
    

  SECTION("test sort_large_plow_convex_convex base_gap=2"){
    const int macro_tile_length =10;
    const int macro_tile_start = 10;
    {
      const int l3ordered_start=macro_tile_start-(2);
      const int l3ordered_length = macro_tile_length + (2)*2;
      nsort_macro_tile(list_copy.data()+l3ordered_start ,
		       l3ordered_length,
		       2,2);
    }
    
    {
      std::vector<int> gaps{1};
      std::vector<int> macro_tile_starts{10};
      int macro_tile_length = 10;
      int base_gap = 2;
      sorter.sort_large_plow_convex_convex(base_gap,
					   gaps,
					   macro_tile_starts,
					   macro_tile_length,
					   32,
					   48*1024);
    }

    
    sorter.extract_result(list);
    for(int ielement=0; ielement<list.size() ; ielement++){
      CAPTURE(ielement);
      CHECK(list[ielement]==list_copy[ielement]);
    }
  }
  
  SECTION("test sort_large_plow_convex_convex base_gap=1"){
    const int macro_tile_length =10;
    const int macro_tile_start = 10;
    {
      const int l3ordered_start=macro_tile_start-(3+2+1);
      const int l3ordered_length = macro_tile_length + (3+2+1)*2;
      nsort_macro_tile(list_copy.data()+l3ordered_start ,
		       l3ordered_length,
		       3,3);
    }
    {
      // 
      const int l2ordered_start=macro_tile_start-(2+1);
      const int l2ordered_length = macro_tile_length + (2+1)*2;
      nsort_macro_tile(list_copy.data()+l2ordered_start ,
		       l2ordered_length,
		       2,2);
    }
    {
      // the first element of the macro tile is the first element that is fully
      // 1-ordered, therefore it has to be conditionally exchanged with the element before.
      // therefore we need to start sorting at one before the start of the macro tile
      // same at the end of the macro_tile. 
      const int l1ordered_start=macro_tile_start-(1);
      const int l1ordered_length = macro_tile_length + (1)*2;
      nsort_macro_tile(list_copy.data()+l1ordered_start ,
		       l1ordered_length,
		       1,1);
    }
    
    {
      std::vector<int> gaps{3,2,1};
      std::vector<int> macro_tile_starts{10};
      std::vector<int> macro_tile_ends{20};
      int macro_tile_length = 10;
      int base_gap = 1;
      sorter.sort_large_plow_convex_convex(base_gap,
					   gaps,
					   macro_tile_starts,
					   macro_tile_length,
					   32,
					   48*1024);
    }

    
    SECTION("test only sort_large_plow_convex_convex base_gap=1"){
      {
	// the first element of the macro tile is the first element that is fully
	// 1-ordered, therefore it has to be conditionally exchanged with the element before.
	// therefore we need to start sorting at one before the start of the macro tile
	// same at the end of the macro_tile. 
	const int l1ordered_start=macro_tile_start-(1);
	const int l1ordered_length = macro_tile_length + (1)*2;
	nsort_macro_tile(list_copy.data()+l1ordered_start ,
			 l1ordered_length,
			 1,1);
      }
      sorter.extract_result(list);
      for(int ielement=0; ielement<list.size() ; ielement++){
	CAPTURE(ielement);
	CHECK(list[ielement]==list_copy[ielement]);
      }
    }
    SECTION("test combined sort_large_plow base_gap=1"){
      {
	std::vector<int> gaps{3,2,1};
	std::vector<int> macro_tile_starts{0};
	std::vector<int> macro_tile_ends{10};
	int base_gap = 1;
	sorter.sort_large_plow_blocked_blocked(base_gap,
					       gaps,
					       macro_tile_starts,
					       macro_tile_ends,
					       32,
					       48*1024);
      }
      {
	std::vector<int> gaps{3,2,1};
	std::vector<int> macro_tile_starts{20};
	std::vector<int> macro_tile_ends{30};
	int base_gap = 1;
	sorter.sort_large_plow_blocked_blocked(base_gap,
					       gaps,
					       macro_tile_starts,
					       macro_tile_ends,
					       32,
					       48*1024);				       
      }
      nsort_macro_tile(list_copy.data() ,
		       30,
		       1,1);
      sorter.extract_result(list);
      for(int ielement=0; ielement<list.size() ; ielement++){
	CAPTURE(ielement);
	CHECK(list[ielement]==list_copy[ielement]);
      }
    }
    
  }
    
  SECTION("test sort_large_plow_blocked_blocked"){
    nsort_macro_tile(list_copy.data() ,
		     30,
		     1,1);
    {
      std::vector<int> gaps{3,2,1};
      std::vector<int> macro_tile_starts{0};
      std::vector<int> macro_tile_ends{30};
      int base_gap = 1;
      sorter.sort_large_plow_blocked_blocked(base_gap,
					   gaps,
					   macro_tile_starts,
					   macro_tile_ends,
					   32,
					   48*1024);
    }

    
    sorter.extract_result(list);
    for(int ielement=0; ielement<list.size() ; ielement++){
      CAPTURE(ielement);
      CHECK(list[ielement]==list_copy[ielement]);
    }
  }
  
}

