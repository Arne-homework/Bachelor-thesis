#include <catch2/catch_test_macros.hpp>

#include "basic_sort.hpp"



TEST_CASE("test basic_sort","[basic_sort]"){
  std::vector<float> list{4.0f,3.0f,2.0f,1.0f};
  using namespace prattsort;
  basic_sort(list);
  CHECK(list[0] == 1.0);
  CHECK(list[1] == 2.0);
  CHECK(list[2] == 3.0);
  CHECK(list[3] == 4.0);
}
