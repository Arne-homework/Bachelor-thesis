#ifndef PRATTSORT_UTILITY_FILL_SORT_HPP
#define PRATTSORT_UTILITY_FILL_SORT_HPP
#include <vector>

namespace prattsort_utility{

  void random_fill(std::vector<float>&, int, int scale =1000000);


  void nsort_macro_tile(float* , int, int, int);

}





#endif //PRATTSORT_UTILITY_FILL_SORT_HPP
