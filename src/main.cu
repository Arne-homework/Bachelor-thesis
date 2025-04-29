#include <stdio.h>

#include <cuda_runtime.h>


//#include <helper_cuda.h>

__global__ void vectorAdd(const float *A, const float *B, float *C,
                          int numElements) {
  int i = blockDim.x * blockIdx.x + threadIdx.x;

  if (i < numElements) {
    C[i] = A[i] + B[i] + 0.0f;
  }
}


float* allocate_host_memory(const size_t size, const char* on_fail ){
  float* ret = (float *)malloc(size);
  if(ret == NULL){
    fputs(on_fail, stderr);
    exit(EXIT_FAILURE);
  }
  return ret;
}


float* allocate_device_memory(const size_t size, const char* on_fail1, const char* on_fail2){
  float *d_f = NULL;
  cudaError_t err = cudaMalloc((void **)&d_f, size);

  if (err != cudaSuccess) {
    fprintf(stderr, "%s%s%s",
	    on_fail1,
            cudaGetErrorString(err),
	    on_fail2);
    exit(EXIT_FAILURE);
  }
  return d_f;

}

int main2(){

  cudaError_t err= cudaSuccess;

  int nelements = 5000;
  
  size_t size = nelements*sizeof(float);

  
  // Allocate the host input vector A
  float *h_A = allocate_host_memory(size, "failed to allocate A\n");

  // Allocate the host input vector B
  float *h_B = allocate_host_memory(size, "failed to allocate B\n");

  // Allocate the host output vector C
  float *h_C = allocate_host_memory(size, "failed to allocate C\n");


  
  // Initialize the host input vectors
  for (int i = 0; i < nelements; ++i) {
    h_A[i] = rand() / (float)RAND_MAX;
    h_B[i] = rand() / (float)RAND_MAX;
  }


  float *d_A = allocate_device_memory(size, "Failed to allocate device vector A (error code ",")!\n");
  
  float *d_B = NULL;
  err = cudaMalloc((void **)&d_B, size);

  if (err != cudaSuccess) {
    fprintf(stderr, "Failed to allocate device vector B (error code %s)!\n",
            cudaGetErrorString(err));
    exit(EXIT_FAILURE);
  }


  float *d_C = NULL;
  err = cudaMalloc((void **)&d_C, size);

  if (err != cudaSuccess) {
    fprintf(stderr, "Failed to allocate device vector C (error code %s)!\n",
            cudaGetErrorString(err));
    exit(EXIT_FAILURE);
  }


  printf("Copy data to device");
  err = cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);

  if (err != cudaSuccess) {
    fprintf(stderr,
            "Failed to copy vector A from host to device (error code %s)!\n",
            cudaGetErrorString(err));
    exit(EXIT_FAILURE);
  }


  printf("Copy data to device");
  err = cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice);

  if (err != cudaSuccess) {
    fprintf(stderr,
            "Failed to copy vector B from host to device (error code %s)!\n",
            cudaGetErrorString(err));
    exit(EXIT_FAILURE);
  }

  ////////////////////////////////////////////////////////////////////////
  {
    int threadsPerBlock = 256;
    int blocksPerGrid = (nelements+threadsPerBlock - 1)/threadsPerBlock;

    vectorAdd<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, nelements);
    err = cudaGetLastError();
    
    if (err != cudaSuccess) {
    fprintf(stderr, "Failed to launch vectorAdd kernel (error code %s)!\n",
            cudaGetErrorString(err));
    exit(EXIT_FAILURE);
    }
  }


  err = cudaFree(d_A);

  if (err != cudaSuccess){
    fprintf(stderr, "Failed to free device vector A (error code %s)!\n",
            cudaGetErrorString(err));
    exit(EXIT_FAILURE);

  }


  err = cudaFree(d_B);

  if (err != cudaSuccess){
    fprintf(stderr, "Failed to free device vector B (error code %s)!\n",
            cudaGetErrorString(err));
    exit(EXIT_FAILURE);

  }

  err = cudaFree(d_C);

  if (err != cudaSuccess){
    fprintf(stderr, "Failed to free device vector  (error code %s)!\n",
            cudaGetErrorString(err));
    exit(EXIT_FAILURE);

  }

  free(h_A);
  free(h_B);
  free(h_C);
  
  return 0;
}
