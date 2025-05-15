#include <catch2/catch_test_macros.hpp>
#include <cassert>

#include <iostream>
#include <string>

#include "private/serial_sorter_implementation.hpp"
#include "utility/fill_sort.hpp"





TEST_CASE("test serial_sorter_implementation with 30 elements", "[serial_sorter_implementation]"){
  using namespace prattsort::optsort;
  using namespace prattsort_utility;

  constexpr int nelements = 30; 
  std::vector<float> list(nelements);
  random_fill(list, 45345612);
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
    

  SECTION("test sort_large_plow_convex_convex"){
    nsort_macro_tile(list_copy.data()+5,21, 3,3);
    nsort_macro_tile(list_copy.data()+8,15, 2,2);
    nsort_macro_tile(list_copy.data()+10,11, 1,1);
    {
      std::vector<int> gaps{3,2,1};
      std::vector<int> macro_tile_starts{10};
      std::vector<int> macro_tile_ends{20};
      int macro_tile_length = 10;
      int base_gap = 1;
      sorter.sort_large_plow_convex_convex(base_gap,
					   gaps,
					   macro_tile_starts,
					   macro_tile_ends,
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

}
