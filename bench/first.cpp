
#include <benchmark/benchmark.h>


#include "prattsort/basic_sort.hpp"
#include "utility/fill_sort.hpp"


static void BM_BasicSort_SimpleTest(benchmark::State& state){
  using namespace prattsort;
  using namespace prattsort_utility;
  std::vector<float> list(state.range(0));
  random_fill(list, 45345612, 100000);
  for(auto _: state){
    basic_sort(list);

  }
  
}
BENCHMARK(BM_BasicSort_SimpleTest)->RangeMultiplier(10)->Range(1000,10000000);
BENCHMARK(BM_BasicSort_SimpleTest)->Arg(20000000);


BENCHMARK_MAIN();
