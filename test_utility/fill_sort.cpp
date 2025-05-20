#include <range/v3/all.hpp>
#include <random>
#include "utility/fill_sort.hpp"

namespace prattsort_utility{
  void random_fill(std::vector<float>& list, int seed, int scale){
    std::mt19937_64 generator(seed);
    
    std::uniform_int_distribution<int>  int_distribution(-1*scale,scale);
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
}
