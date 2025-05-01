#ifndef PRATTSORT_OPTIMIZED_SORT_HPP
#define PRATTSORT_OPTIMIZED_SORT_HPP

#include <vector>

namespace prattsort {
  /** @brief a basic unoptimized gpu based prattsort implementation
   *
   *
   */
  void optimized_sort(std::vector<float>& );

  /** @brief exception to denote, that an allocation of device memory failed.
   */
  class bad_device_alloc: std::exception{
  };

  /** @brief exception to denote, that a deallocation of device memory failed.
   */
  class bad_device_dealloc: std::exception{
  };


}

#endif //PRATTSORT_OPTIMIZED_SORT_HPP
