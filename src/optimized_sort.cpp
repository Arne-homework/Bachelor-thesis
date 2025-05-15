#include <stdio.h>

#include <iostream>
#include <vector>
#include <array>
#include <memory>


#include "prattsort/optimized_sort.hpp"
#include "prattsort/exception.hpp"


namespace prattsort{




  
  void OptimizedSorter::sort_internal_GF_GTX_1060_1000000(prattsort::optsort::SerialSorterImplementation& sorter){

    {
      std::vector<int> gaps{9,12,6,3,16,8,4,2,1};
      sorter.sort_extracted_subsequence(3*3*3*3*3 * 3*3*3*3*3 * 3,
				      gaps,
				      128,
				      48*1024);
    }
  }


  
  void OptimizedSorter::sort_internal_GF_GTX_1060_1000(prattsort::optsort::SerialSorterImplementation& sorter){

    {
      std::vector<int> gaps{32,16,24,8,36,12,4,18,6,2,27,9,3,1};
      sorter.sort_extracted_subsequence(  27,
					  gaps,
					  32,
					  48*1024);
    }
    /*
    {
      std::vector<int> gaps{16,8,4,2,1};
      sorter.sort_extracted_subsequence(36,
					gaps,
					64,
					48*1024);
    }
    {
       std::vector<int> gaps{24,12,6,3,16,8,4,2,1};
       sorter.sort_extracted_subsequence(32,
					 gaps,
					 32,
					 48*1024);
					 }*/
  }



  void OptimizedSorter::sort_internal_GF_GTX_1060_30(prattsort::optsort::SerialSorterImplementation&sorter){

    {
      std::vector<int> gaps{27,18,9,24,12,6,16,8,4};
      int base_gap=1;
      sorter.sort_extracted_subsequence(base_gap,
					gaps,
					32,
					48*1024);
    }
    {
      std::vector<int> gaps{3,2,1};
      std::vector<int> macro_tile_starts{10};
      std::vector<int> macro_tile_ends{20};
      int macro_tile_length = 10;
      int base_gap = 1;
      sorter.sort_large_plow_convex_convex(base_gap,
					   gaps,
					   macro_tile_starts,
					   macro_tile_ends,
					   macro_tile_length,
					   32,
					   48*1024);
    }
    
  }

      
  
  void OptimizedSorter::sort_internal(prattsort::optsort::SerialSorterImplementation& sorter){
    std::cout << sorter.list_size() << std::endl;
    if(sorter.list_size() == 30){
      sort_internal_GF_GTX_1060_30(sorter);
    }else if(sorter.list_size() == 1000){
      sort_internal_GF_GTX_1060_1000(sorter);
    }else if (sorter.list_size() == 1000000){
      sort_internal_GF_GTX_1060_1000000(sorter);
    } else {
      throw unhandled_size();
    }

  }
  


  void OptimizedSorter::sort(std::vector<float>& host_list){
    prattsort::optsort::SerialSorterImplementation
      sorter = prattsort::optsort::SerialSorterImplementation::create(host_list);
    
    this->sort_internal(sorter);

    sorter.extract_result(host_list);

  }

  
}
    
