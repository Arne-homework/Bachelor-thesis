#include <catch2/catch_test_macros.hpp>
#include <cassert>

#include <fstream>
#include <iostream>
#include <string>

#include "prattsort/basic_sort.hpp"
#include "prattsort/optimized_sort.hpp"
#include "utility/fill_sort.hpp"



TEST_CASE("test basic_sort with random", "[basic_sort]"){
  using namespace prattsort;
  using namespace prattsort_utility;
  std::vector<float> list(100000);
  random_fill(list, 45345612);
  std::vector<float> list_copy(list);
  nsort_macro_tile(list_copy.data(), list_copy.size(), 1,1);
  basic_sort(list);
  for(int ielement=0; ielement<list.size() ; ielement++){
    CAPTURE(ielement);
    CHECK(list[ielement]==list_copy[ielement]);
  }
}

  

TEST_CASE("test basic_sort","[basic_sort]"){
  std::vector<float> list{4.0f,3.0f,2.0f,1.0f};
  using namespace prattsort;
  using namespace prattsort_utility;
  basic_sort(list);
  CHECK(list[0] == 1.0);
  CHECK(list[1] == 2.0);
  CHECK(list[2] == 3.0);
  CHECK(list[3] == 4.0);
}

const std::string output_filename{"save.test"};


TEST_CASE("test optimized_sort with 1000 elements", "[optimized_sort]" ){
  constexpr int nelements = 1000; // OptimizedSorter implements only for few array sizes
  using namespace prattsort;
  using namespace prattsort_utility;

  
  std::vector<float> list(nelements);
  random_fill(list, 45345612);
  std::vector<float> list_copy(list);
  nsort_macro_tile(list_copy.data(), list_copy.size(), 27,27);
  //  nsort_macro_tile(list_copy.data(), list_copy.size(), 36,36);
  //  nsort_macro_tile(list_copy.data(), list_copy.size(), 32,32);

  OptimizedSorter sorter{};
  sorter.sort(list);

  
  for(int ielement=0; ielement<list.size() ; ielement++){
    CAPTURE(ielement);
    CHECK(list[ielement]==list_copy[ielement]);
  }

}


TEST_CASE("test optimized_sort with 30 elements", "[optimized_sort]" ){
  constexpr int nelements = 30; // OptimizedSorter implements only for few array sizes
  using namespace prattsort;
  using namespace prattsort_utility;

  
  std::vector<float> list(nelements);
  random_fill(list, 45345612);
  std::vector<float> list_copy(list);
  nsort_macro_tile(list_copy.data(), list_copy.size(), 9,9);
  nsort_macro_tile(list_copy.data(), list_copy.size(), 6,6);
  nsort_macro_tile(list_copy.data(), list_copy.size(), 4,4);
  //  nsort_macro_tile(list_copy.data()+10,13, 3,3);

  nsort_macro_tile(list_copy.data()+5,21, 3,3);
  nsort_macro_tile(list_copy.data()+8,15, 2,2);
  nsort_macro_tile(list_copy.data()+10,11, 1,1);
  /*
  std::cout<< "list:[" ;
  for(auto& element: list){
    std::cout<< element << ", " ;
  }
  std::cout << "]" <<std::endl;
  */
  
  
  OptimizedSorter sorter{};
  sorter.sort(list);
  /*
  std::cout<< "list_after:[" ;
  for(auto& element: list){
    std::cout<< element << ", " ;
  }
  std::cout << "]" <<std::endl;
  */
  /*
  std::cout<< "lscp:[" ;
  for(auto& element: list_copy){
    std::cout<< element << ", " ;
  }
  std::cout << "]" <<std::endl;
  */
  
  for(int ielement=0; ielement<list.size() ; ielement++){
    CAPTURE(ielement);
    CHECK(list[ielement]==list_copy[ielement]);
  }

}


TEST_CASE("test optimized_sort with 1000000 elements", "[optimized_sort]" ){
  constexpr int nelements = 1000000; // OptimizedSorter implements only for few array sizes
  using namespace prattsort;
  using namespace prattsort_utility;

  constexpr int base_gap = 3*3*3*3*3 * 3*3*3*3*3 * 3;

  std::vector<float> list(nelements);
  random_fill(list, 45345612);
  std::vector<float> list_copy(list);
  nsort_macro_tile(list_copy.data(), list_copy.size(), base_gap,base_gap);

  OptimizedSorter sorter{};
  sorter.sort(list);

  
  for(int ielement=0; ielement<list.size() ; ielement++){
    CAPTURE(ielement);
    CHECK(list[ielement]==list_copy[ielement]);
  }

}
