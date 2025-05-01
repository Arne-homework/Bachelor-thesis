#ifndef PRATTSORT_PRIVATE_BASIC_SORT_HPP
#define PRATTSORT_PRIVATE_BASIC_SORT_HPP

#include <vector>

namespace prattsort {
  
  /** @brief implements a basic_sort pass
   *
   * internal, here for testing
   *
   */
  void basic_sort_pass(float* device_list, std::size_t size, std::size_t gap);
  
}

#endif //PRATTSORT_PRIVATE_BASIC_SORT_HPP
