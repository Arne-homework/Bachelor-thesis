#ifndef PRATTSORT_PRATTSORT_EXCEPTION_HPP
#define PRATTSORT_PRATTSORT_EXCEPTION_HPP
#include <exception>

namespace prattsort{
 /** @brief exception to denote, that an allocation of device memory failed.
   */
  class bad_device_alloc: public std::exception{
  public:
    const char* what()const noexcept{
      return "bad_device_alloc";
    }
  };

  /** @brief exception to denote, that a deallocation of device memory failed.
   */
  class bad_device_dealloc: public std::exception{
  public:
    const char* what()const noexcept{
      return "bad_device_dealloc";
    }
  };

  /** @brief exception to denote, that a copy (either to the device or from it) failed.
   */
  class bad_cuda_copy: public std::exception{
  public:
    const char* what()const noexcept{
      return "bad_cuda_copy";
    }
  };

  class bad_cuda_kernel_launch: public std::exception{
  public:
    const char* what()const noexcept{
      return "bad_cuda_kernel_launch";
    }
  };

  /** @brief an exception denoting that the implementation is not prepared to handle an input of this size
   */
  class unhandled_size: public std::exception{
  public:
    const char* what()const noexcept{
      return "unhandled_size";
    }

  };

  /** @brief an exception denoting that the implementation is not prepared to this value of an parameter
   */
  class unhandled_parameter: public std::exception{
  public:
    const char* what()const noexcept{
      return "unhandled parameter";
    }
  };
}

#endif //PRATTSORT_PRATTSORT_EXCEPTION_HPP
