#ifndef PRATTSORT_PRATTSORT_OPTIMIZED_SORT_HPP
#define PRATTSORT_PRATTSORT_OPTIMIZED_SORT_HPP

#include <vector>
#include "prattsort/serial_sorter_implementation.hpp"
namespace prattsort {
  /** @brief asdf
   *
   *
   */
  class OptimizedSorter{
  public:

    /** @brief sort the vector list.
     *
     * Note: Only vectors of  specific lengths can be handled.
     */ 
    void sort(std::vector<float>& list);


    
  private:
    void sort_internal(prattsort::optsort::SerialSorterImplementation&);

    
    void sort_internal_GF_GTX_1060_30(prattsort::optsort::SerialSorterImplementation&);
    
    void sort_internal_GF_GTX_1060_1000(prattsort::optsort::SerialSorterImplementation&);
   
    void sort_internal_GF_GTX_1060_1000000(prattsort::optsort::SerialSorterImplementation&);
    
    
  };
}

#endif //PRATTSORT_PRATTSORT_OPTIMIZED_SORT_HPP
