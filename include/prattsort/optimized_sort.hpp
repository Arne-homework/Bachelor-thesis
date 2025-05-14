#ifndef PRATTSORT_PRATTSORT_OPTIMIZED_SORT_HPP
#define PRATTSORT_PRATTSORT_OPTIMIZED_SORT_HPP

#include <vector>

namespace prattsort {
  /** @brief asdf
   *
   *
   */
  class OptimizedSorter{
  public:
    void sort(std::vector<float>& host_list);


    
  private:
    void sort_extracted_sequence(float* device_list, int size);

    void sort_extracted_subsequence_m(float* list, int size, int base_gap, std::vector<int>& gaps, int nthreads_per_block, int shared_memory );

    void sort_large_plow_convex_convex_m(float* list,
					 int list_size,
					 int base_gap,
					 std::vector<int>& gaps,
					 std::vector<int>& macro_tile_starts,
					 std::vector<int>& macro_tile_ends,
					 int max_macro_tile_length_micro_tiles,
					 int nthreads_per_block,
					 int shared_memory
				       );
    
    void sort_internal(float* device_list, int size);

    
    void sort_internal_GF_GTX_1060_30(float* list, int size);
    
    void sort_internal_GF_GTX_1060_1000(float* device_list, int size);
   
    void sort_internal_GF_GTX_1060_1000000(float* device_list, int size);
    
    //    static OptimizedSorter create_sorter();

    
  };
}

#endif //PRATTSORT_PRATTSORT_OPTIMIZED_SORT_HPP
