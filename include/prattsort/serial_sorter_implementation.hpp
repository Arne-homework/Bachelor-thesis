#ifndef PRATTSORT_PRATTSORT_SERIAL_SORTER_IMPLEMENTATION_HPP
#define PRATTSORT_PRATTSORT_SERIAL_SORTER_IMPLEMENTATION_HPP

#include <memory>
#include <vector>


#include "prattsort/device_uptr.hpp"

namespace prattsort {
  class OptimizedSorter;

  namespace optsort{

    /**@brief wraps a list on the gpu and implements the available kernel on it.
     *
     * 
     */
    class SerialSorterImplementation{
      friend class prattsort::OptimizedSorter;
    private:
      device_uptr_t<float> list_uptr_{};
      int list_size_ = 0;
    private:      
      SerialSorterImplementation(device_uptr_t<float>&& list_uptr, int list_size ):
	list_uptr_(std::move(list_uptr)),
	list_size_ (list_size){}
      
    public: // this should be private, only accessible from OptimizedSorter,
            // however to test it, we need access.

      /** @brief creates an instance from a vector.
       *
       * allocates a sufficient list on the gpu and copies the contents of the vector onto the gpu. 
       *
       */
      static SerialSorterImplementation create(const std::vector<float>& host_list);

      /** @brief size of the list it contains.
       *
       */
      std::size_t list_size(){
	return this->list_size_;
      }

      /** @brief implements a large plow with both ends being convex
       *
       * implements a large plow (base_gap>block_size) with both spin up and tear down regions being
       * convex ( adjacent tiles are not sorted before).
       */
      void sort_large_plow_convex_convex(int base_gap,
					 std::vector<int> & gaps,
					 std::vector<int> & macro_tile_starts,
					 int macro_tile_length_micro_tiles,
					 int nthreads_per_block,
					 int shared_memory);

      /** @brief implements a large plow with both ends being blocked
       *
       * implements a large plow (base_gap>block_size) with both spin up and tear down regions being
       * convex ( adjacent tiles are not sorted before).
       */
      void sort_large_plow_blocked_blocked(int base_gap,
					   std::vector<int> & gaps,
					   std::vector<int> & macro_tile_starts,
					   std::vector<int> & macro_tile_ends,
					   int nthreads_per_block,
					   int shared_memory);

      /** @brief implements the sorting of a p-chain
       *
       * 
       */
      void sort_extracted_subsequence(int base_gap,
				      std::vector<int>& gaps,
				      int nthreads_per_block,
				      int shared_memory);

      /** @brief calculates the amount of shared memory a single thread needs. 
       *
       */
      static int calculate_shared_memory_per_thread(std::vector<int>& gaps);
      
      /** @brief copies the content from the list on the gpu back to the vector.
       *
       */
      void extract_result(std::vector<float>& host_list );
    };
    
  }
}


#endif // PRATTSORT_PRATTSORT_SERIAL_SORTER_IMPLEMENTATION_HPP
