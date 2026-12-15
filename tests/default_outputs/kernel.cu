#include "device.cuh"

__global__ void kernel(int* out) { out[threadIdx.x] = twice(threadIdx.x); }
