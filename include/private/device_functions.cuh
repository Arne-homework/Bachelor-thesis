#ifndef PRATTSORT_PRIVATE_DEVICE_FUNCTIONS_CUH
#define PRATTSORT_PRIVATE_DEVICE_FUNCTIONS_CUH

namespace prattsort{
  namespace optsort{

    //// compare and exchange on the device
    void __device__ device_compare_exchange_kernel(float* lower, float* higher){
      if(*lower > *higher ){
	float tmp = *lower ;
	*lower = *higher   ;
	*higher = tmp      ;
      }
    }

	
  }
}

#endif //PRATTSORT_PRIVATE_DEVICE_FUNCTIONS_CUH
