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


    
    void sort_internal(float* device_list, int size);


    
    void sort_internal_GF_GTX_1060_1000(float* device_list, int size);
   
    void sort_internal_GF_GTX_1060_1000000(float* device_list, int size);
    
    //    static OptimizedSorter create_sorter();

    
  };
}

#endif //PRATTSORT_PRATTSORT_OPTIMIZED_SORT_HPP
