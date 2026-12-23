#include "helper.cuh"

__device__ int device_helper(int x) { return x + 1; }

int host_helper(int x) { return x + 1; }
