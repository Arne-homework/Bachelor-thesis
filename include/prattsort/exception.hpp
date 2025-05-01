#ifndef PRATTSORT_PRATTSORT_EXCEPTION_HPP
#define PRATTSORT_PRATTSORT_EXCEPTION_HPP
#include <exception>

namespace prattsort{
 /** @brief exception to denote, that an allocation of device memory failed.
   */
  class bad_device_alloc: std::exception{
  };

  /** @brief exception to denote, that a deallocation of device memory failed.
   */
  class bad_device_dealloc: std::exception{
  };
}

#endif //PRATTSORT_PRATTSORT_EXCEPTION_HPP
