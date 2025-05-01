#include <catch2/catch_test_macros.hpp>
#include <cassert>
#include <random>
#include <range/v3/all.hpp>
#include "basic_sort.hpp"
#include "optimized_sort.hpp"


void random_fill(std::vector<float>& list, int seed){
  std::mt19937_64 generator(seed);

  std::uniform_int_distribution<int>  int_distribution(-100,100);
  for(auto& element: list){
    element = static_cast<float>(int_distribution(generator));
  }
}



void nsort_macro_tile(float* tile_start, int size, int stride, int micro_tile_size){
  assert(micro_tile_size<=stride);
   for(uint64_t istart = 0; istart < micro_tile_size; istart++){
    auto r = ranges::make_subrange(tile_start+istart,tile_start+size)| ranges::views::stride(stride);
    ranges::sort(r,[](const float& a, const float& b )->bool{
      return a<b;
    });
  }
}



TEST_CASE("test basic_sort with random", "[basic_sort]"){
  using namespace prattsort;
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
  basic_sort(list);
  CHECK(list[0] == 1.0);
  CHECK(list[1] == 2.0);
  CHECK(list[2] == 3.0);
  CHECK(list[3] == 4.0);
}


TEST_CASE("test optimized_sort", "[optimized_sort]" ){
  std::vector<float> list{4.0f,3.0f,2.0f,1.0f};
  using namespace prattsort;
  optimized_sort(list);

}
